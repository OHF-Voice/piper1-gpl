"""Tests for preparing and loading a VITS training dataset."""

import json
import logging
import types
import wave

import pytest

dataset_module = pytest.importorskip("piper_tts.train.vits.dataset")
utils_module = pytest.importorskip("piper_tts.train.vits.utils")

CACHE_SUFFIXES = ("phonemes.pt", "audio.pt", "spec.pt")


def _data_module(tmp_path, rows, *, espeak_voice="en-us", phoneme_type=None, **kwargs):
    audio_dir = tmp_path / "wavs"
    audio_dir.mkdir()
    lines = []
    for utt_id, text in rows:
        (audio_dir / f"{utt_id}.wav").write_bytes(b"")
        lines.append(f"{utt_id}|{text}\n")
    csv_path = tmp_path / "metadata.csv"
    csv_path.write_text("".join(lines), encoding="utf-8")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    data = dataset_module.VitsDataModule(
        csv_path=csv_path,
        cache_dir=cache_dir,
        espeak_voice=espeak_voice,
        config_path=tmp_path / "config.json",
        voice_name="test",
        audio_dir=audio_dir,
        batch_size=1,
        validation_split=0.0,
        num_test_examples=0,
        phoneme_type=phoneme_type,
        **kwargs,
    )
    data.piper_config = types.SimpleNamespace(speaker_id_map={})
    return data


def _write_cache(data, row_number, text, suffixes=CACHE_SUFFIXES):
    cache_id = utils_module.get_cache_id(row_number, text)
    for suffix in suffixes:
        (data.cache_dir / f"{cache_id}.{suffix}").write_bytes(b"")


def _dataset_size(data) -> int:
    return len(data.train_dataset) + len(data.val_dataset) + len(data.test_dataset)


def test_prepare_data_keeps_lithuanian_vocative_phonemes(tmp_path, monkeypatch):
    text = "Labas, mama."
    data = _data_module(
        tmp_path, [("utt1", text)], espeak_voice="lt", phoneme_type="lithuanian"
    )
    # Audio is already cached; only the training phoneme cache needs rebuilding.
    _write_cache(data, 1, text, ("audio.pt", "spec.pt"))
    monkeypatch.setattr(dataset_module, "SileroVoiceActivityDetector", lambda: None)

    data.prepare_data()

    cache_id = utils_module.get_cache_id(1, text)
    phonemes = (data.cache_dir / f"{cache_id}.phonemes.txt").read_text("utf-8")
    assert "ˈmaːːma" in phonemes


def test_prepare_data_writes_hop_length_to_config(tmp_path, monkeypatch):
    """Alignments and streaming turn frames into samples with hop_length."""
    data = _data_module(tmp_path, [("utt1", "hello")], hop_length=512)
    _write_cache(data, 1, "hello", ("audio.pt", "spec.pt"))
    monkeypatch.setattr(dataset_module, "SileroVoiceActivityDetector", lambda: None)

    data.prepare_data()

    config = json.loads(data.config_path.read_text("utf-8"))
    assert config["hop_length"] == 512


def _write_wav(path, num_samples=8000, sample_rate=16000):
    wav_file: wave.Wave_write = wave.open(str(path), "wb")
    with wav_file:
        wav_file.setparams((1, 2, sample_rate, 0, "NONE", "NONE"))
        wav_file.writeframes(b"\x00\x10" * num_samples)


@pytest.mark.parametrize("suffix", CACHE_SUFFIXES)
def test_prepare_data_resumes_after_an_interrupted_write(tmp_path, monkeypatch, suffix):
    """A cache file that was cut off must not be taken for a finished one."""
    data = _data_module(
        tmp_path,
        [("utt1", "hello")],
        phoneme_type="text",
        sample_rate=16000,
        trim_silence=False,
    )
    _write_wav(data.audio_dir / "utt1.wav")
    monkeypatch.setattr(dataset_module, "SileroVoiceActivityDetector", lambda: None)
    torch_save = dataset_module.torch.save

    def interrupted_save(tensor, path):
        torch_save(tensor, path)
        if path.name.endswith(suffix):
            path.write_bytes(path.read_bytes()[:100])
            raise KeyboardInterrupt

    with monkeypatch.context() as context:
        context.setattr(dataset_module.torch, "save", interrupted_save)
        with pytest.raises(KeyboardInterrupt):
            data.prepare_data()

    data.prepare_data()
    data.setup("fit")

    cache_id = utils_module.get_cache_id(1, "hello")
    assert {path.name for path in data.cache_dir.iterdir()} == {
        "phoneme_counts.json",
        *(f"{cache_id}.{s}" for s in ("txt", "phonemes.txt", *CACHE_SUFFIXES)),
    }
    utterance = data.train_dataset[0]
    assert utterance.text == "hello"
    assert len(utterance.phoneme_ids) > 0
    assert utterance.audio_norm.numel() == 8000
    assert utterance.spec_length == 8000 // data.hop_length


@pytest.mark.parametrize(
    ("missing", "warning"),
    [
        ("phonemes.pt", "Missing phoneme ids"),
        ("audio.pt", "Missing normalized audio"),
        ("spec.pt", "Missing mel spec"),
    ],
)
def test_setup_skips_an_utterance_with_a_missing_cache_file(
    tmp_path, caplog, missing, warning
):
    data = _data_module(tmp_path, [("utt1", "hello"), ("utt2", "world")])
    _write_cache(data, 1, "hello", [s for s in CACHE_SUFFIXES if s != missing])
    _write_cache(data, 2, "world")

    with caplog.at_level(logging.WARNING):
        data.setup("fit")

    assert _dataset_size(data) == 1
    assert warning in caplog.text


def test_setup_raises_when_no_utterance_is_usable(tmp_path):
    data = _data_module(tmp_path, [("utt1", "hello")])

    with pytest.raises(ValueError, match="No usable utterances"):
        data.setup("fit")


def _add_bom(csv_path):
    # Notepad and Excel on Windows save a UTF-8 metadata.csv with a BOM
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())


def test_setup_keeps_the_first_utterance_of_a_csv_with_a_bom(tmp_path, caplog):
    data = _data_module(tmp_path, [("utt1", "hello"), ("utt2", "world")])
    _write_cache(data, 1, "hello")
    _write_cache(data, 2, "world")
    _add_bom(data.csv_path)

    with caplog.at_level(logging.WARNING):
        data.setup("fit")

    assert _dataset_size(data) == 2
    assert "Missing audio file" not in caplog.text


def test_prepare_data_keeps_the_first_utterance_of_a_csv_with_a_bom(
    tmp_path, monkeypatch, caplog
):
    data = _data_module(
        tmp_path, [("utt1", "hello"), ("utt2", "world")], phoneme_type="text"
    )
    # Audio is already cached; only the phoneme cache needs building.
    _write_cache(data, 1, "hello", ("audio.pt", "spec.pt"))
    _write_cache(data, 2, "world", ("audio.pt", "spec.pt"))
    _add_bom(data.csv_path)
    monkeypatch.setattr(dataset_module, "SileroVoiceActivityDetector", lambda: None)

    with caplog.at_level(logging.WARNING):
        data.prepare_data()

    cache_id = utils_module.get_cache_id(1, "hello")
    assert (data.cache_dir / f"{cache_id}.phonemes.pt").exists()
    assert "Missing audio file" not in caplog.text
