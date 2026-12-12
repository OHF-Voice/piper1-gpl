"""--data-dir replaces the current directory instead of adding to it.

The flag used argparse's "append" with the current directory as its default,
so "--data-dir X" searched [cwd, X]: a voice in the current directory won over
the one in X, and the HTTP server downloaded voices into the current directory
(its download directory defaults to the first data directory). In the Docker
image that is /app rather than the /data volume.
"""

import shutil
import sys
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest

from piper_tts import PiperVoice

_TEST_VOICE = Path(__file__).parent / "test_voice.onnx"


def _add_voice(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{name}.onnx"
    shutil.copy(_TEST_VOICE, model_path)
    shutil.copy(f"{_TEST_VOICE}.json", f"{model_path}.json")
    return model_path


class _Loaded(Exception):
    """Stops the CLI at the voice it would load."""


def _cli_model_path(monkeypatch: pytest.MonkeyPatch, argv: List[str]) -> Path:
    from piper_tts.__main__ import main  # pylint: disable=import-outside-toplevel

    def load(model_path, *args, **kwargs):
        raise _Loaded(model_path)

    monkeypatch.setattr(PiperVoice, "load", load)
    monkeypatch.setattr(sys, "argv", ["piper", *argv, "-f", "out.wav"])
    with pytest.raises(_Loaded) as loaded:
        main()

    return Path(loaded.value.args[0])


def test_cli_data_dir_replaces_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_voice(tmp_path / "cwd", "voice")
    data_model = _add_voice(tmp_path / "data", "voice")
    monkeypatch.chdir(tmp_path / "cwd")

    model_path = _cli_model_path(
        monkeypatch, ["-m", "voice", "--data-dir", str(tmp_path / "data")]
    )
    assert model_path == data_model


def test_cli_data_dir_defaults_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_model = _add_voice(tmp_path, "voice")
    monkeypatch.chdir(tmp_path)

    assert _cli_model_path(monkeypatch, ["-m", "voice"]) == cwd_model


def test_cli_data_dir_repeated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    second_model = _add_voice(tmp_path / "second", "voice")
    (tmp_path / "first").mkdir()
    monkeypatch.chdir(tmp_path)

    model_path = _cli_model_path(
        monkeypatch,
        ["-m", "voice", "--data-dir", "first", "--data-dir", str(tmp_path / "second")],
    )
    assert model_path == second_model


def test_http_data_dir_replaces_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http_server = pytest.importorskip(
        "piper_tts.http_server", reason="Flask (the http extra) is not installed"
    )

    _add_voice(tmp_path / "cwd", "cwd_voice")
    (tmp_path / "cwd" / "default").mkdir()
    _add_voice(tmp_path / "data", "default")
    data_dir = tmp_path / "data"
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.setattr(
        sys,
        "argv",
        ["piper_tts.http_server", "-m", "default", "--data-dir", str(data_dir)],
    )

    with (
        patch.object(http_server.Flask, "run", autospec=True) as run,
        patch.object(http_server, "download_voice", return_value="new_voice") as dl,
    ):
        http_server.main()

        with run.call_args.args[0].test_client() as client:
            voices = client.get("/voices")
            download = client.post("/download", json={"voice": "new_voice"})

    assert voices.status_code == 200
    assert list(voices.get_json()) == ["default"]

    assert download.status_code == 200
    assert Path(dl.call_args.args[1]) == data_dir


def test_cli_skips_directories_named_like_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "voice").mkdir()
    (tmp_path / "first" / "voice.onnx").mkdir(parents=True)
    model = _add_voice(tmp_path / "second", "voice")

    assert _cli_model_path(
        monkeypatch,
        ["-m", "voice", "--data-dir", "first", "--data-dir", str(tmp_path / "second")],
    ) == model
