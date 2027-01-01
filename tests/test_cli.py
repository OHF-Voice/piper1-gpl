"""Tests for the command-line interface."""

import io
import json
import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, Literal, Optional, Union

import pytest

from piper_tts import __main__ as piper_main
from piper_tts.__main__ import main

_TESTS_DIR = Path(__file__).parent


@pytest.mark.parametrize(
    "output_args",
    [["-f", "line.wav"], ["-d", ".", "--output-dir-naming", "text"]],
)
def test_output_does_not_overwrite_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_args: list[str],
) -> None:
    """Protect even an input file that has not been read yet."""
    monkeypatch.chdir(tmp_path)
    Path("first.txt").write_text("line", encoding="utf-8")
    second = tmp_path / "line.wav"
    second.write_text("original text", encoding="utf-8")
    argv = ["piper", "-m", str(_TESTS_DIR / "test_voice.onnx")]
    argv += ["-i", "first.txt", "-i", str(second), *output_args]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 2
    assert str(second) in capsys.readouterr().err
    assert second.read_bytes() == b"original text"


@pytest.mark.parametrize("config_flag", ["-c", "--config"])
@pytest.mark.parametrize("adjacent_config", [False, True])
def test_custom_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_flag: str,
    adjacent_config: bool,
) -> None:
    """Use the requested config rather than an adjacent config, if present."""
    model_path = tmp_path / "voice.onnx"
    shutil.copy(_TESTS_DIR / "test_voice.onnx", model_path)
    config = json.loads(
        (_TESTS_DIR / "test_voice.onnx.json").read_text(encoding="utf-8")
    )
    if adjacent_config:
        (tmp_path / "voice.onnx.json").write_text(json.dumps(config), encoding="utf-8")
    config["audio"]["sample_rate"] = 16000
    config["phoneme_type"] = "text"
    config_path = tmp_path / "custom.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output_path = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper",
            "-m",
            str(model_path),
            config_flag,
            str(config_path),
            "-f",
            str(output_path),
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("a"))

    main()

    with wave.open(str(output_path), "rb") as wav_input:
        assert wav_input.getframerate() == 16000
        assert wav_input.getnframes() > 0


def test_stdout_wav_without_reopening_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
    """Write a complete WAV to stdout without reopening the temporary file."""
    model_path = tmp_path / "voice.onnx"
    model_path.touch()
    samples = b"\x00\x00\x01\x00"
    voice = SimpleNamespace(
        config=SimpleNamespace(sample_rate=16000),
        synthesize=lambda *_: [SimpleNamespace(audio_int16_bytes=samples)],
    )

    def open_wav(file: Union[str, BinaryIO], mode: Literal["wb"]) -> wave.Wave_write:
        if isinstance(file, str):
            raise PermissionError("Windows cannot reopen the temporary file by name")
        return wave.open(file, mode)

    monkeypatch.setattr(piper_main.PiperVoice, "load", lambda *_args, **_kwargs: voice)
    monkeypatch.setattr(piper_main, "wave", SimpleNamespace(open=open_wav))
    monkeypatch.setattr(sys, "argv", ["piper", "-m", str(model_path), "-f", "-"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("a"))

    main()

    with wave.open(io.BytesIO(capsysbinary.readouterr().out), "rb") as wav_input:
        assert wav_input.getparams()[:4] == (1, 2, 16000, 2)
        assert wav_input.readframes(2) == samples


@pytest.mark.parametrize("version_flag", ["-V", "--version"])
def test_version(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version_flag: str,
) -> None:
    """Print the installed package version and exit, without a model."""
    monkeypatch.setattr(piper_main, "version", lambda _name: "1.2.3")
    monkeypatch.setattr(sys, "argv", ["piper", version_flag])

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "piper 1.2.3\n"


def test_version_not_installed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print an unknown version when piper-tts has no package metadata."""

    def version(name: str) -> str:
        raise piper_main.PackageNotFoundError(name)

    monkeypatch.setattr(piper_main, "version", version)
    monkeypatch.setattr(sys, "argv", ["piper", "--version"])

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "piper unknown\n"


def test_intra_op_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward the thread count to the ONNX session and synthesize normally."""
    load = piper_main.PiperVoice.load
    counts = []

    def load_voice(*args, **kwargs) -> piper_main.PiperVoice:
        voice = load(*args, **kwargs)
        counts.append(voice.session.get_session_options().intra_op_num_threads)
        return voice

    output = tmp_path / "out.wav"
    argv = ["piper", "-m", str(_TESTS_DIR / "test_voice.onnx"), "-f", str(output)]
    monkeypatch.setattr(piper_main.PiperVoice, "load", load_voice)
    monkeypatch.setattr(sys, "argv", [*argv, "--intra-op-threads", "2", "--", "a"])
    main()
    assert counts == [2]
    with wave.open(str(output), "rb") as wav:
        assert wav.getnframes() > 0


def test_negative_intra_op_threads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report a usage error before loading a model."""
    monkeypatch.setattr(
        sys, "argv", ["piper", "-m", "none", "--intra-op-threads", "-1"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--intra-op-threads" in capsys.readouterr().err


@pytest.mark.parametrize("extra_models_dir", [None, "extra"])
def test_extra_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_models_dir: Optional[str]
) -> None:
    """Voices download extra models to --extra-models-dir, else the current dir."""
    voices: list[piper_main.PiperVoice] = []
    load = piper_main.PiperVoice.load

    def load_voice(*args, **kwargs) -> piper_main.PiperVoice:
        voices.append(load(*args, **kwargs))
        return voices[-1]

    argv = ["piper", "-m", str(_TESTS_DIR / "test_voice.onnx")]
    argv += ["-f", str(tmp_path / "out.wav")]
    if extra_models_dir:
        argv += ["--extra-models-dir", str(tmp_path / extra_models_dir)]

    monkeypatch.setattr(piper_main.PiperVoice, "load", load_voice)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", io.StringIO("a"))
    monkeypatch.chdir(tmp_path)

    main()

    assert [voice.download_dir for voice in voices] == [
        tmp_path / (extra_models_dir or "")
    ]


@pytest.mark.parametrize("text", ["Hello", "--version", "a -- b"])
def test_text_after_option_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """The option separator is not part of the text to synthesize."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper",
            "-m",
            str(_TESTS_DIR / "test_voice.onnx"),
            "--output-dir",
            str(tmp_path),
            "--output-dir-naming",
            "text",
            "--",
            text,
        ],
    )
    main()
    assert [path.name for path in tmp_path.glob("*.wav")] == [f"{text}.wav"]
