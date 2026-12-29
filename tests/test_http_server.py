"""Tests for the HTTP synthesis server."""

import io
import json
import shutil
import struct
import sys
import wave
from pathlib import Path
from typing import List, Optional
from unittest.mock import patch

import numpy as np
import pytest

from piper_tts import PiperVoice

http_server = pytest.importorskip(
    "piper_tts.http_server", reason="Flask (the http extra) is not installed"
)

_TESTS_DIR = Path(__file__).parent
_TEST_VOICE = _TESTS_DIR / "test_voice.onnx"


@pytest.mark.parametrize(
    "content_type", ["application/json", "application/x-www-form-urlencoded"]
)
def test_synthesize_returns_wav_content_type(
    monkeypatch: pytest.MonkeyPatch, content_type: str
) -> None:
    """Declare the synthesized WAV as audio in the HTTP response."""
    monkeypatch.setattr(
        sys, "argv", ["piper_tts.http_server", "--model", str(_TEST_VOICE)]
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client:
        response = client.post(
            "/synthesize",
            data=json.dumps({"text": "This is a test."}),
            content_type=content_type,
        )

    assert response.status_code == 200
    assert response.mimetype == "audio/wav"


@pytest.mark.parametrize("endpoint", ["/synthesize", "/download"])
@pytest.mark.parametrize(
    "body",
    [
        b"{",
        b"null",
        b"[]",
        b"{}",
        b'{"text": 1, "voice": 1}',
        b'{"text": " ", "voice": " "}',
    ],
)
def test_invalid_request_returns_bad_request(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, body: bytes
) -> None:
    """Reject malformed JSON and missing or invalid required fields as client errors."""
    monkeypatch.setattr(
        sys, "argv", ["piper_tts.http_server", "--model", str(_TEST_VOICE)]
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client, patch.object(
        http_server, "download_voice"
    ) as download:
        response = client.post(endpoint, data=body, content_type="application/json")

    assert response.status_code == 400
    download.assert_not_called()


@pytest.mark.parametrize(
    "setting",
    [
        '"speaker_id": "one"',
        '"speaker_id": ""',
        '"speaker_id": Infinity',
        '"length_scale": "slow"',
        '"length_scale": [1]',
        '"length_scale": NaN',
        '"noise_scale": ""',
        '"noise_w_scale": {}',
        '"sentence_silence": Infinity',
        '"voice": ["a"]',
        '"speaker": {"id": 1}',
    ],
)
def test_invalid_setting_returns_bad_request(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """Reject optional settings of the wrong type as client errors."""
    monkeypatch.setattr(
        sys, "argv", ["piper_tts.http_server", "--model", str(_TEST_VOICE)]
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client:
        response = client.post(
            "/synthesize",
            data=f'{{"text": "a", {setting}}}',
            content_type="application/json",
        )

    assert response.status_code == 400


def test_settings_defaults_and_numeric_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    """A null setting counts as left out, and numbers may be sent as strings."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["piper_tts.http_server", "-m", str(_TEST_VOICE), "--length-scale", "1.5"],
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    data = {
        "text": "a",
        "voice": None,
        "speaker": None,
        "speaker_id": "0",
        "length_scale": None,
        "noise_scale": "0.5",
    }
    with run.call_args.args[0].test_client() as client, patch.object(
        http_server.PiperVoice, "synthesize", return_value=[]
    ) as synthesize:
        response = client.post("/synthesize", json=data)

    assert response.status_code == 200
    syn_config = synthesize.call_args.args[1]
    assert syn_config.speaker_id == 0
    assert syn_config.length_scale == 1.5
    assert syn_config.noise_scale == 0.5


def test_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report that the server is up without synthesizing anything."""
    monkeypatch.setattr(
        sys, "argv", ["piper_tts.http_server", "--model", str(_TEST_VOICE)]
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy"}


@pytest.mark.parametrize("sentence_count", [2, 3])
@pytest.mark.parametrize("sentence_silence", [0.0, 0.25, 0.30])
def test_sentence_silence(
    monkeypatch: pytest.MonkeyPatch,
    sentence_count: int,
    sentence_silence: float,
) -> None:
    """Silence must contain whole int16 samples between every sentence."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper_tts.http_server",
            "--model",
            str(_TEST_VOICE),
            "--sentence-silence",
            str(sentence_silence),
        ],
    )
    # Capture the app without starting a network listener.
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    app = run.call_args.args[0]
    app.config["TESTING"] = True
    with app.test_client() as client:
        response = client.post(
            "/synthesize", json={"text": "This is a test. " * sentence_count}
        )
    assert response.status_code == 200

    # Inspect the data chunk directly: wave.readframes(getnframes()) hides an
    # orphan byte when the header advertises a partial frame (issue #253).
    raw = response.data
    data_offset = raw.index(b"data") + 4
    data_size = struct.unpack_from("<I", raw, data_offset)[0]
    pcm = raw[data_offset + 4 : data_offset + 4 + data_size]
    assert len(pcm) == data_size

    with wave.open(io.BytesIO(raw), "rb") as wav_input:
        sample_rate = wav_input.getframerate()
        assert sample_rate == 22050
        assert wav_input.getsampwidth() == 2
        assert wav_input.getnchannels() == 1
        frame_size = wav_input.getsampwidth() * wav_input.getnchannels()
        assert data_size % frame_size == 0, f"partial PCM frame ({data_size} bytes)"

        # The test voice emits one second of zeros per sentence.
        sentence_bytes = sample_rate * frame_size
        silence_samples = int(sample_rate * sentence_silence)
        silence_bytes = silence_samples * frame_size
        expected_bytes = (
            sentence_count * sentence_bytes + (sentence_count - 1) * silence_bytes
        )
        assert data_size == expected_bytes
        assert wav_input.getnframes() == expected_bytes // frame_size
        assert wav_input.readframes(wav_input.getnframes()) == pcm

    for gap in range(sentence_count - 1):
        start = (gap + 1) * sentence_bytes + gap * silence_bytes
        silence = pcm[start : start + silence_bytes]
        assert len(silence) // frame_size == silence_samples
        assert silence == bytes(silence_bytes)


def test_sentence_silence_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request's sentence_silence overrides --sentence-silence and is aligned."""
    pytest.importorskip("flask")

    def phoneme_ids_to_audio(self, phoneme_ids, *args, **kwargs):
        # 256 samples per phoneme id
        return np.zeros(256 * len(phoneme_ids)), np.full(len(phoneme_ids), 256)

    monkeypatch.setattr(
        http_server.PiperVoice, "phoneme_ids_to_audio", phoneme_ids_to_audio
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["piper_tts.http_server", "-m", str(_TEST_VOICE), "--sentence-silence", "0.1"],
    )
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client:
        info = client.get("/info").get_json()
        assert info["voice"]["defaults"]["sentence_silence"] == 0.1

        response = client.post(
            "/synthesize", json={"text": "Test 1. Test 2.", "sentence_silence": 0.25}
        )
        assert response.status_code == 200
        alignments = client.get("/info").get_json()["last"]["alignments"]

    with wave.open(io.BytesIO(response.data), "rb") as wav_input:
        sample_rate = wav_input.getframerate()
        num_samples = wav_input.getnframes()

    # The silence between the sentences is aligned, so the web page's timeline
    # stays in sync with the audio
    phonemes = [alignment["phoneme"] for alignment in alignments]
    eos_idx = phonemes.index("$")
    assert phonemes[eos_idx : eos_idx + 3] == ["$", "_", "^"]
    assert alignments[eos_idx + 1]["seconds"] == pytest.approx(
        int(sample_rate * 0.25) / sample_rate
    )
    assert sum(alignment["seconds"] for alignment in alignments) == pytest.approx(
        num_samples / sample_rate
    )


@pytest.mark.parametrize("voice_name", [None, "alternate"])
@pytest.mark.parametrize("prepatched", [False, True])
def test_voice_alignments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    voice_name: Optional[str],
    prepatched: bool,
) -> None:
    """Return alignments for both default and lazily loaded voices."""
    pytest.importorskip("flask")
    onnx = pytest.importorskip("onnx")
    from flask import Flask

    from piper_tts.http_server import main

    # Add a duration tensor to the silence-generating test voice. One text
    # phoneme produces five ids: BOS, PAD, 'a', PAD, EOS.
    model = onnx.load(str(_TESTS_DIR / "test_voice.onnx"))
    model.graph.initializer.append(
        onnx.helper.make_tensor("durations", onnx.TensorProto.FLOAT, [5], [1.0] * 5)
    )
    model.graph.node.append(onnx.helper.make_node("Ceil", ["durations"], ["w_ceil"]))
    if prepatched:
        model.graph.output.append(
            onnx.helper.make_tensor_value_info("w_ceil", onnx.TensorProto.FLOAT, [5])
        )

    config = json.loads(
        (_TESTS_DIR / "test_voice.onnx.json").read_text(encoding="utf-8")
    )
    config["phoneme_type"] = "text"
    for name in ("default", "alternate"):
        onnx.save(model, str(tmp_path / f"{name}.onnx"))
        (tmp_path / f"{name}.onnx.json").write_text(
            json.dumps(config), encoding="utf-8"
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper_tts.http_server",
            "-m",
            str(tmp_path / "default.onnx"),
            "--data-dir",
            str(tmp_path),
        ],
    )
    with patch.object(Flask, "run", autospec=True) as run:
        main()
    client = run.call_args.args[0].test_client()
    data = {"text": "a"}
    if voice_name is not None:
        data["voice"] = voice_name

    # A second request also exercises the loaded-voice cache.
    for _ in range(2):
        response = client.post("/synthesize", json=data)
        assert response.status_code == 200
        with wave.open(io.BytesIO(response.data), "rb") as wav_input:
            assert wav_input.getnframes() == 22050

        info = client.get("/info").get_json()
        assert info["last"]["alignments"] == [
            {"phoneme": "^", "seconds": pytest.approx(512 / 22050)},
            {"phoneme": "a", "seconds": pytest.approx(512 / 22050)},
            {"phoneme": "$", "seconds": pytest.approx(256 / 22050)},
        ]


@pytest.mark.parametrize("extra_models_dir", [None, "extra"])
def test_extra_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_models_dir: Optional[str]
) -> None:
    """Default and lazily loaded voices download extra models to the same dir."""
    for name in ("default", "alternate"):
        shutil.copy(_TEST_VOICE, tmp_path / f"{name}.onnx")
        shutil.copy(f"{_TEST_VOICE}.json", tmp_path / f"{name}.onnx.json")

    voices: List[PiperVoice] = []
    load = http_server.PiperVoice.load

    def load_voice(*args, **kwargs) -> PiperVoice:
        voices.append(load(*args, **kwargs))
        return voices[-1]

    argv = ["piper_tts.http_server", "-m", "default", "--data-dir", str(tmp_path)]
    if extra_models_dir:
        argv += ["--extra-models-dir", str(tmp_path / extra_models_dir)]

    monkeypatch.setattr(http_server.PiperVoice, "load", load_voice)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.chdir(tmp_path)
    with patch.object(http_server.Flask, "run", autospec=True) as run:
        http_server.main()

    with run.call_args.args[0].test_client() as client:
        response = client.post("/synthesize", json={"text": "a", "voice": "alternate"})
    assert response.status_code == 200

    expected_dir = tmp_path / (extra_models_dir or "")
    assert [voice.download_dir for voice in voices] == [expected_dir, expected_dir]
