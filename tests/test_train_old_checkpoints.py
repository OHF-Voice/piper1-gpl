"""Tests for loading checkpoints written by older versions of the training code.

The regressions these guard against (#108, #132): the published checkpoints
were written by the original piper_train, which kept pathlib paths in their
hyperparameters along with dozens that VitsModel no longer takes (sample_bytes,
dataset_dir, every Trainer argument of the time). Since torch 2.6 made
weights_only=True the default, loading one failed on "Unsupported global:
GLOBAL pathlib.PosixPath", and once past that, --ckpt_path failed on "Subcommand
'fit' does not accept option 'model.sample_bytes'".
"""

# pickle._Pickler is the pure-Python pickler, the one that can be subclassed
# to control how a class is named in the pickle.
# pylint: disable=protected-access

import io
import json
import logging
import pathlib
import pickle
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
lightning = pytest.importorskip("lightning")
cli_module = pytest.importorskip("piper_tts.train.__main__")
checkpoint_module = pytest.importorskip("piper_tts.train.checkpoint")
lightning_module = pytest.importorskip("piper_tts.train.vits.lightning")

VitsModel = lightning_module.VitsModel

_TEST_DIR = Path(__file__).parent

# Smaller than any real voice, but the same architecture
_TINY = {
    "inter_channels": 16,
    "hidden_channels": 16,
    "filter_channels": 32,
    "n_layers": 2,
    "upsample_initial_channel": 16,
}

# What piper_train saved beyond VitsModel's current arguments, abridged
_PIPER_TRAIN_HPARAMS = {
    "sample_bytes": 2,
    "channels": 1,
    "quality": "medium",
    "checkpoint_epochs": 1,
    "num_workers": 1,
    "accelerator": "gpu",
    "devices": 1,
    "resume_from_checkpoint": None,
    "dataset_dir": pathlib.PurePosixPath("/data/lessac"),
    "default_root_dir": pathlib.PurePosixPath("/data/lessac"),
    "dataset": [pathlib.PurePosixPath("/data/lessac/dataset.jsonl")],
}


class _PosixPath:
    """Stand-in that a pickle names as PosixPath"""


class _WindowsPath:
    """Stand-in that a pickle names as WindowsPath"""


def _path_pickler(path_module: str) -> types.ModuleType:
    """A pickle module that writes paths as <path_module>.PosixPath and so on.

    Python 3.13 names pathlib.PosixPath "pathlib._local.PosixPath" in a pickle,
    and every other version "pathlib.PosixPath", as in the published
    checkpoints. This writes either one on any Python, and writes a Windows
    path even where one cannot be created.
    """
    names = {_PosixPath: "PosixPath", _WindowsPath: "WindowsPath"}

    class Pickler(pickle._Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, pathlib.PureWindowsPath):
                return (_WindowsPath, (str(obj),))

            if isinstance(obj, pathlib.PurePath):
                return (_PosixPath, (str(obj),))

            return NotImplemented

        def save_global(self, obj, name=None):
            if obj in names:
                self.write(pickle.GLOBAL + f"{path_module}\n{names[obj]}\n".encode())
                self.memoize(obj)
            else:
                super().save_global(obj, name)

    module = types.ModuleType(f"{path_module}_pickle")
    module.Pickler = Pickler  # type: ignore[attr-defined]
    return module


def _save(ckpt: dict, path: Path, path_module: str = "pathlib") -> Path:
    torch.save(ckpt, path, pickle_module=_path_pickler(path_module))
    return path


def _tiny_model():
    return VitsModel(mos_metric=None, **_TINY)


def _piper_train_ckpt(model, tmp_path: Path) -> Path:
    """A checkpoint shaped like the published ones."""
    hparams = dict(model.hparams)
    del hparams["mos_metric"]  # newer than piper_train
    hparams.update(_PIPER_TRAIN_HPARAMS)

    return _save(
        {
            "epoch": 2164,
            "global_step": 1355540,
            "pytorch-lightning_version": "1.7.7",
            "state_dict": model.state_dict(),
            "hparams_name": "kwargs",
            "hyper_parameters": hparams,
        },
        tmp_path / "piper_train.ckpt",
    )


@pytest.fixture(autouse=True)
def _restore_safe_globals():
    """Keep the paths these tests allow from leaking into other tests."""
    saved = torch.serialization.get_safe_globals()
    yield
    torch.serialization.clear_safe_globals()
    torch.serialization.add_safe_globals(saved)


# -- torch.load ---------------------------------------------------------------


@pytest.mark.parametrize("path_module", ["pathlib", "pathlib._local"])
def test_paths_load_with_weights_only(tmp_path, path_module):
    ckpt_path = _save(
        {"dataset": [pathlib.PurePosixPath("/data/lessac/dataset.jsonl")]},
        tmp_path / "paths.ckpt",
        path_module,
    )
    with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
        torch.load(ckpt_path, weights_only=True)

    checkpoint_module.allow_checkpoint_paths()
    loaded = torch.load(ckpt_path, weights_only=True)

    assert loaded["dataset"] == [pathlib.PurePosixPath("/data/lessac/dataset.jsonl")]


def test_windows_paths_load_anywhere(tmp_path):
    ckpt_path = _save(
        {"dataset_dir": pathlib.PureWindowsPath(r"C:\data\lessac")},
        tmp_path / "windows.ckpt",
    )

    checkpoint_module.allow_checkpoint_paths()
    loaded = torch.load(ckpt_path, weights_only=True)

    assert loaded["dataset_dir"] == pathlib.PureWindowsPath(r"C:\data\lessac")


# -- python3 -m piper_tts.train fit --ckpt_path ------------------------------------


def _parse_fit_args(monkeypatch, tmp_path: Path, *args: str):
    """Run piper_tts.train's main() up to, but not including, Trainer.fit."""
    clis: list = []
    monkeypatch.setattr(
        cli_module.VitsLightningCLI,
        "_run_subcommand",
        lambda cli, subcommand: clis.append(cli),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper_tts.train",
            "fit",
            "--data.voice_name",
            "test",
            "--data.csv_path",
            str(tmp_path / "metadata.csv"),
            "--data.cache_dir",
            str(tmp_path / "cache"),
            "--data.espeak_voice",
            "en-us",
            "--data.config_path",
            str(tmp_path / "config.json"),
            "--model.mos_metric",
            "none",
            "--trainer.accelerator",
            "cpu",
            "--trainer.logger",
            "false",
            "--trainer.default_root_dir",
            str(tmp_path),
            *args,
        ],
    )
    cli_module.main()

    assert len(clis) == 1
    return clis[0]


def _ignored_hparams(caplog) -> list:
    return [
        record.args[1].split(", ")
        for record in caplog.records
        if record.getMessage().startswith("Ignoring hyperparameters")
    ]


def test_ckpt_path_from_piper_train(monkeypatch, tmp_path, caplog):
    ckpt_path = _piper_train_ckpt(_tiny_model(), tmp_path)
    caplog.set_level(logging.INFO)

    cli = _parse_fit_args(
        monkeypatch,
        tmp_path,
        "--ckpt_path",
        str(ckpt_path),
        "--model.hidden_channels",
        "64",
    )

    stale = sorted(set(_PIPER_TRAIN_HPARAMS) - {"dataset"})
    assert _ignored_hparams(caplog) == [stale]
    hparams = cli.model.hparams
    assert not set(stale) & set(hparams)
    assert hparams["dataset"] is None  # VitsModel takes it, but ignores it
    # The checkpoint's hyperparameters still win over --model.* flags, as
    # they do in LightningCLI
    assert hparams["hidden_channels"] == 16
    assert cli.model.model_g.enc_p.emb.weight.shape[1] == 16

    # Trainer.fit loads the checkpoint again, with torch's default
    # weights_only=True
    assert torch.load(ckpt_path)["hyper_parameters"]["dataset_dir"] == (
        pathlib.PurePosixPath("/data/lessac")
    )


def test_ckpt_path_from_this_trainer(monkeypatch, tmp_path, caplog):
    """Resuming a run of this trainer still merges everything."""
    model = _tiny_model()
    ckpt_path = tmp_path / "last.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": {
                **dict(model.hparams),
                "_instantiator": "lightning.pytorch.cli.instantiate_module",
            },
        },
        ckpt_path,
    )
    caplog.set_level(logging.INFO)

    cli = _parse_fit_args(monkeypatch, tmp_path, "--ckpt_path", str(ckpt_path))

    assert not _ignored_hparams(caplog)
    assert cli.model.hparams["hidden_channels"] == 16


# -- export_onnx, export_generator and infer_torch ----------------------------


def test_load_piper_train_ckpt(tmp_path):
    model = _tiny_model()
    ckpt_path = _piper_train_ckpt(model, tmp_path)

    loaded = checkpoint_module.load_vits_model(ckpt_path)

    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


def test_load_ckpt_with_stale_hparams_from_the_cli(tmp_path):
    """A checkpoint saved through LightningCLI names an instantiator that runs
    its hyperparameters through jsonargparse, which rejected stale ones."""
    model = _tiny_model()
    ckpt_path = tmp_path / "cli.ckpt"
    torch.save(
        {
            "pytorch-lightning_version": lightning.__version__,
            "state_dict": model.state_dict(),
            "hyper_parameters": {
                **dict(model.hparams),
                "phonemes_path": "/data/phonemes.json",
                "_instantiator": "lightning.pytorch.cli.instantiate_module",
            },
        },
        ckpt_path,
    )

    loaded = checkpoint_module.load_vits_model(ckpt_path)

    assert loaded.hparams["hidden_channels"] == 16


def test_export_onnx_piper_train_ckpt(monkeypatch, tmp_path):
    pytest.importorskip("onnx")
    export_onnx = pytest.importorskip("piper_tts.train.export_onnx")
    ckpt_path = _piper_train_ckpt(_tiny_model(), tmp_path)
    onnx_path = tmp_path / "voice.onnx"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_onnx",
            "--checkpoint",
            str(ckpt_path),
            "--output-file",
            str(onnx_path),
        ],
    )
    export_onnx.main()

    assert onnx_path.stat().st_size > 0


def test_infer_torch_piper_train_ckpt(monkeypatch, tmp_path):
    infer_torch = pytest.importorskip("piper_tts.train.infer_torch")
    ckpt_path = _piper_train_ckpt(_tiny_model(), tmp_path)
    output_dir = tmp_path / "wavs"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer_torch",
            "--checkpoint",
            str(ckpt_path),
            "--config",
            str(_TEST_DIR / "test_voice.onnx.json"),
            "--output-dir",
            str(output_dir),
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"text": "Test."}) + "\n"))
    infer_torch.main()

    assert (output_dir / "0.wav").stat().st_size > 44
