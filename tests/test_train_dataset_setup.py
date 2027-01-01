"""Tests for preparing and loading a VITS training dataset."""

import json
import logging
import os
import types

import pytest

from piper_tts import PiperVoice
from piper_tts.phoneme_ids import phonemes_to_ids
from piper_tts.phonemize_espeak import EspeakPhonemizer

dataset_module = pytest.importorskip("piper_tts.train.vits.dataset")
utils_module = pytest.importorskip("piper_tts.train.vits.utils")

CACHE_SUFFIXES = ("phonemes.pt", "audio.pt", "spec.pt")

_TEST_VOICE = os.path.join(os.path.dirname(__file__), "test_voice.onnx")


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


def _trained_phoneme_ids(tmp_path, monkeypatch, text, **kwargs):
    """Phoneme ids that prepare_data caches for an utterance with this text."""
    data = _data_module(tmp_path, [("utt1", text)], **kwargs)
    _write_cache(data, 1, text, ("audio.pt", "spec.pt"))
    monkeypatch.setattr(dataset_module, "SileroVoiceActivityDetector", lambda: None)

    data.prepare_data()

    cache_id = utils_module.get_cache_id(1, text)
    phoneme_ids_path = data.cache_dir / f"{cache_id}.phonemes.pt"
    return dataset_module.torch.load(phoneme_ids_path).tolist()


def _flat_ids(phonemes):
    return [p_id for sentence in phonemes for p_id in phonemes_to_ids(sentence)]


@pytest.mark.parametrize(
    "text",
    [
        "ذهب الطالب إلى المدرسة.",
        "ذَهَبَ الطالب إلى المَدْرَسَة.",  # some diacritics already there
        "كتب الطالب برنامج Python في البيت.",
    ],
)
def test_arabic_is_trained_on_the_phonemes_the_voice_speaks(
    tmp_path, monkeypatch, text
):
    """PiperVoice adds diacritics to Arabic text, so training must as well."""
    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.espeak_voice = "ar"

    trained = _trained_phoneme_ids(tmp_path, monkeypatch, text, espeak_voice="ar")

    assert trained == _flat_ids(voice.phonemize(text))


def test_arabic_can_be_trained_on_the_text_as_written(tmp_path, monkeypatch):
    text = "ذهب الطالب إلى المدرسة."

    trained = _trained_phoneme_ids(
        tmp_path, monkeypatch, text, espeak_voice="ar", use_tashkeel=False
    )

    assert trained == _flat_ids(EspeakPhonemizer().phonemize("ar", text))


def test_only_arabic_is_diacritized(tmp_path, monkeypatch):
    def unexpected():
        raise AssertionError("TashkeelDiacritizer was created")

    monkeypatch.setattr(dataset_module, "TashkeelDiacritizer", unexpected)
    text = "این یک کتاب است."  # Persian, written in Arabic script

    trained = _trained_phoneme_ids(tmp_path, monkeypatch, text, espeak_voice="fa")

    assert trained == _flat_ids(EspeakPhonemizer().phonemize("fa", text))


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
