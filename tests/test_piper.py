"""Tests for Piper."""

import io
import shutil
import struct
import sys
import wave
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime
import pytest

from piper_tts import AudioChunk, PiperVoice, SynthesisConfig
from piper_tts.config import PhonemeType
from piper_tts.const import BOS, EOS, PAD
from piper_tts.phonemize_espeak import EspeakPhonemizer

from . import EN_US_VOWEL_CLUSTERS

_DIR = Path(__file__).parent
_TESTS_DIR = _DIR
_TEST_VOICE = _TESTS_DIR / "test_voice.onnx"
_TEST_CONFIG = _TESTS_DIR / "test_voice.onnx.json"


def test_load_voice() -> None:
    """Test loading a voice that generates silence."""
    voice = PiperVoice.load(_TEST_VOICE)
    assert voice.config.sample_rate == 22050
    assert voice.config.num_symbols == 256
    assert voice.config.num_speakers == 1
    assert voice.config.phoneme_type == "espeak"
    assert voice.config.espeak_voice == "en-us"


def test_load_voice_cuda_preloads_libraries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that use_cuda loads CUDA libraries first, reporting to stderr."""
    calls: list[str] = []

    def preload_dlls() -> None:
        calls.append("preload")
        print("Failed to load libcudnn.so.9")

    def inference_session(*_args, **kwargs) -> MagicMock:
        calls.append("session")
        assert kwargs["providers"][0][0] == "CUDAExecutionProvider"
        return MagicMock()

    with patch(
        "piper_tts.voice.onnxruntime.preload_dlls", preload_dlls, create=True
    ), patch("piper_tts.voice.onnxruntime.InferenceSession", inference_session):
        PiperVoice.load(_TEST_VOICE, use_cuda=True)

    assert calls == ["preload", "session"]

    # Nothing may reach stdout, which can carry audio (--output-raw, -f -)
    captured = capsys.readouterr()
    assert "libcudnn" not in captured.out
    assert "libcudnn" in captured.err


def test_load_voice_cuda_preload_failure() -> None:
    """Test that a failed preload still creates the CUDA session."""
    with patch(
        "piper_tts.voice.onnxruntime.preload_dlls",
        side_effect=RuntimeError("no CUDA"),
        create=True,
    ), patch("piper_tts.voice.onnxruntime.InferenceSession") as inference_session:
        voice = PiperVoice.load(_TEST_VOICE, use_cuda=True)

    assert voice.session is inference_session.return_value


def test_load_voice_cpu_skips_cuda_preload() -> None:
    """Test that CPU inference doesn't load CUDA libraries."""
    with patch(
        "piper_tts.voice.onnxruntime.preload_dlls", create=True
    ) as preload_dlls, patch("piper_tts.voice.onnxruntime.InferenceSession"):
        PiperVoice.load(_TEST_VOICE)

    preload_dlls.assert_not_called()


_needs_device_choice = pytest.mark.skipif(
    not hasattr(onnxruntime.SessionOptions, "has_providers"),
    reason="onnxruntime < 1.23 can't choose a device in the session options",
)


@_needs_device_choice
def test_load_voice_session_options_policy() -> None:
    """Test that a device policy in the session options is used."""
    calls: list[list[str]] = []

    def choose_cpu(devices, _model_metadata, _runtime_metadata, _max_selections):
        calls.append([device.ep_name for device in devices])
        return [d for d in devices if d.ep_name == "CPUExecutionProvider"]

    session_options = onnxruntime.SessionOptions()
    session_options.set_provider_selection_policy_delegate(choose_cpu)
    voice = PiperVoice.load(_TEST_VOICE, session_options=session_options)

    assert len(calls) == 1
    assert "CPUExecutionProvider" in calls[0]
    assert list(voice.synthesize("Test."))


@_needs_device_choice
def test_load_voice_session_options_devices() -> None:
    """Test that devices in the session options aren't overridden."""
    session_options = onnxruntime.SessionOptions()
    session_options.add_provider_for_devices(
        [
            device
            for device in onnxruntime.get_ep_devices()
            if device.ep_name == "CPUExecutionProvider"
        ],
        {},
    )
    with patch("piper_tts.voice.onnxruntime.InferenceSession") as inference_session:
        PiperVoice.load(_TEST_VOICE, session_options=session_options)

    assert inference_session.call_args.kwargs["sess_options"] is session_options
    assert inference_session.call_args.kwargs["providers"] is None


@_needs_device_choice
def test_load_voice_session_options_conflict_with_cuda() -> None:
    """Test that use_cuda and a device in the session options can't be combined."""
    session_options = onnxruntime.SessionOptions()
    session_options.set_provider_selection_policy(
        onnxruntime.OrtExecutionProviderDevicePolicy.PREFER_CPU
    )
    with pytest.raises(ValueError, match="use_cuda"):
        PiperVoice.load(_TEST_VOICE, use_cuda=True, session_options=session_options)


@pytest.mark.parametrize(
    ("use_cuda", "provider"),
    [(False, "CPUExecutionProvider"), (True, "CUDAExecutionProvider")],
)
def test_load_voice_session_options_without_device(
    use_cuda: bool, provider: str
) -> None:
    """Test that other session options don't change the provider."""
    session_options = onnxruntime.SessionOptions()
    session_options.intra_op_num_threads = 1
    with patch("piper_tts.voice.onnxruntime.preload_dlls", create=True), patch(
        "piper_tts.voice.onnxruntime.InferenceSession"
    ) as inference_session:
        PiperVoice.load(_TEST_VOICE, use_cuda=use_cuda, session_options=session_options)

    assert inference_session.call_args.kwargs["sess_options"] is session_options
    (chosen,) = inference_session.call_args.kwargs["providers"]
    assert (chosen[0] if use_cuda else chosen) == provider


class _ReportsCuda:
    """A CPU session that reports the CUDA provider and records run options."""

    def __init__(self, session, device_id: str) -> None:
        self._session = session
        self._device_id = device_id
        self.run_options: list = []

    def get_providers(self) -> list[str]:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def get_provider_options(self) -> dict:
        return {"CUDAExecutionProvider": {"device_id": self._device_id}}

    def run(self, output_names, input_feed, run_options=None):
        self.run_options.append(run_options)
        return self._session.run(output_names, input_feed)


@pytest.mark.parametrize("device_id", ["0", "1"])
def test_cuda_arena_shrinks_after_each_run(device_id: str) -> None:
    """Test that CUDA runs give unused arena memory back (#102)."""
    voice = PiperVoice.load(_TEST_VOICE)
    voice.session = _ReportsCuda(voice.session, device_id)
    voice.__post_init__()

    list(voice.synthesize("Test 1. Test 2."))

    assert len(voice.session.run_options) == 2
    for run_options in voice.session.run_options:
        assert (
            run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage")
            == f"gpu:{device_id}"
        )


def test_cpu_runs_without_run_options() -> None:
    """Test that CPU sessions are run without run options."""
    voice = PiperVoice.load(_TEST_VOICE)
    assert voice._run_options is None  # pylint: disable=protected-access

    with patch.object(voice, "session", wraps=voice.session) as session:
        list(voice.synthesize("Test."))

    assert session.run.call_count == 1
    assert len(session.run.call_args.args) == 2


def test_phonemize_synthesize() -> None:
    """Test phonemizing and synthesizing."""
    voice = PiperVoice.load(_TEST_VOICE)
    phonemes = voice.phonemize("Test 1. Test 2.")
    assert phonemes == [
        # Test 1.
        ["t", "ˈ", "ɛ", "s", "t", " ", "w", "ˈ", "ʌ", "n", "."],
        # Test 2.
        ["t", "ˈ", "ɛ", "s", "t", " ", "t", "ˈ", "u", "ː", "."],
    ]

    phoneme_ids = [voice.phonemes_to_ids(ps) for ps in phonemes]

    # Test 1.
    assert phoneme_ids[0] == [
        1,  # BOS
        0,
        32,
        0,  # PAD
        120,
        0,
        61,
        0,
        31,
        0,
        32,
        0,
        3,
        0,
        35,
        0,
        120,
        0,
        102,
        0,
        26,
        0,
        10,
        0,
        2,  # EOS
    ]

    # Test 2.
    assert phoneme_ids[1] == [
        1,  # BOS
        0,
        32,
        0,  # PAD
        120,
        0,
        61,
        0,
        31,
        0,
        32,
        0,
        3,
        0,
        32,
        0,
        120,
        0,
        33,
        0,
        122,
        0,
        10,
        0,
        2,  # EOS
    ]

    audio_array = voice.phoneme_ids_to_audio(phoneme_ids[0])
    assert len(audio_array) == voice.config.sample_rate  # 1 second of silence
    assert not any(audio_array)


def test_language_switch_flags_removed() -> None:
    """Test that (language) switch (flags) are removed."""
    phonemizer = EspeakPhonemizer()
    phonemes = phonemizer.phonemize("ar", "test")
    assert phonemes == [["t", "ˈ", "ɛ", "s", "t"]]


def test_synthesize() -> None:
    """Test streaming text to audio synthesis."""
    voice = PiperVoice.load(_TEST_VOICE)
    audio_chunks = list(voice.synthesize("This is a test. This is another test."))

    # One chunk per sentence
    assert len(audio_chunks) == 2
    for chunk in audio_chunks:
        sample_rate = chunk.sample_rate
        assert sample_rate == voice.config.sample_rate
        assert chunk.sample_width == 2
        assert chunk.sample_channels == 1

        # Verify 1 second of silence
        assert len(chunk.audio_float_array) == sample_rate
        assert not any(chunk.audio_float_array)

        assert len(chunk.audio_int16_array) == sample_rate
        assert not any(chunk.audio_int16_array)

        assert len(chunk.audio_int16_bytes) == sample_rate * 2
        assert not any(chunk.audio_int16_bytes)


def test_pcm_conversion_preserves_float_samples() -> None:
    """Clip the scaled samples without changing the source audio."""
    samples = np.array([-1.5, -1, -0.5, 0, 0.5, 1, 1.5], dtype=np.float32)
    original = samples.copy()
    samples.setflags(write=False)
    chunk = AudioChunk(
        sample_rate=22050,
        sample_width=2,
        sample_channels=1,
        audio_float_array=samples,
        phonemes=[],
        phoneme_ids=[],
    )

    expected = np.array(
        [-32767, -32767, -16383, 0, 16383, 32767, 32767], dtype=np.int16
    )
    assert chunk.audio_int16_bytes == expected.tobytes()
    np.testing.assert_array_equal(chunk.audio_float_array, original)


def test_synthesize_wav() -> None:
    """Test text to audio synthesis with WAV output."""
    voice = PiperVoice.load(_TEST_VOICE)

    with io.BytesIO() as wav_io:
        wav_output: wave.Wave_write = wave.open(wav_io, "wb")
        with wav_output:
            voice.synthesize_wav("This is a test. This is another test.", wav_output)

        wav_io.seek(0)
        wav_input: wave.Wave_read = wave.open(wav_io, "rb")
        with wav_input:
            assert wav_input.getframerate() == voice.config.sample_rate
            assert wav_input.getsampwidth() == 2
            assert wav_input.getnchannels() == 1

            # Verify 2 seconds of silence (1 per sentence)
            audio_data = wav_input.readframes(wav_input.getnframes())
            assert (
                len(audio_data)
                == voice.config.sample_rate * wav_input.getsampwidth() * 2
            )
            assert not any(audio_data)


def test_synthesize_wav_no_speech() -> None:
    """Text without speech still gives a valid, empty WAV file."""
    voice = PiperVoice.load(_TEST_VOICE)

    with io.BytesIO() as wav_io:
        wav_output: wave.Wave_write = wave.open(wav_io, "wb")
        with wav_output:
            voice.synthesize_wav("...", wav_output)

        wav_io.seek(0)
        wav_input: wave.Wave_read = wave.open(wav_io, "rb")
        with wav_input:
            assert wav_input.getframerate() == voice.config.sample_rate
            assert wav_input.getsampwidth() == 2
            assert wav_input.getnchannels() == 1
            assert wav_input.getnframes() == 0


def test_cli_no_speech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Input without speech still gives a valid, empty WAV file."""
    from piper_tts.__main__ import main

    output_path = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys, "argv", ["piper", "-m", str(_TEST_VOICE), "-f", str(output_path)]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("...\n"))

    main()

    with wave.open(str(output_path), "rb") as wav_input:
        assert wav_input.getframerate() == 22050
        assert wav_input.getsampwidth() == 2
        assert wav_input.getnchannels() == 1
        assert wav_input.getnframes() == 0


@pytest.mark.parametrize(
    "sentence_silence",
    # At 22050 Hz these all made int(rate * s * 2) odd under the old code, which
    # wrote a half frame of 16-bit PCM between sentences and misaligned the rest
    # of the stream (issue #253). 0.30 is an even control.
    [0.15, 0.25, 0.30, 0.45, 0.75],
)
def test_sentence_silence_even_byte_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentence_silence: float
) -> None:
    """Inter-sentence silence must never leave the WAV data chunk odd-length."""
    from piper_tts.__main__ import main

    output_path = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper",
            "-m",
            str(_TEST_VOICE),
            "-f",
            str(output_path),
            "--sentence-silence",
            str(sentence_silence),
        ],
    )
    # Two sentences => silence is written once, between the chunks.
    monkeypatch.setattr(sys, "stdin", io.StringIO("This is a test. This is another."))

    main()

    with wave.open(str(output_path), "rb") as wav_input:
        assert wav_input.getsampwidth() == 2
        assert wav_input.getnchannels() == 1

    # Read the on-disk `data` chunk size field directly. This is the byte the
    # bug leaves odd; wave's own reader hides it because readframes() returns
    # getnframes() * frame_size, silently dropping the trailing orphan byte.
    raw = output_path.read_bytes()
    data_idx = raw.find(b"data")
    data_size = struct.unpack("<I", raw[data_idx + 4 : data_idx + 8])[0]

    # A 16-bit mono data chunk must be a whole number of frames (even byte count).
    assert data_size % 2 == 0, f"odd data chunk ({data_size} bytes)"

    # No trailing orphan byte was written: the data chunk is exactly the two
    # one-second chunks (test voice emits 1 s of silence per sentence at 22050 Hz)
    # plus a whole number of silence samples.
    sample_rate = 22050
    silence_samples = int(sample_rate * sentence_silence)
    expected_bytes = (sample_rate * 2 * 2) + (silence_samples * 2)
    assert data_size == expected_bytes


@pytest.mark.parametrize("output_arg", ["-f", "--output-raw", "play"])
def test_sentence_silence_between_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_arg: str
) -> None:
    """Silence goes after every sentence but the last, also across lines."""
    from piper_tts import __main__ as piper_main

    output_path = tmp_path / "out.wav"
    argv = ["piper", "-m", str(_TEST_VOICE), "--sentence-silence", "0.5"]
    if output_arg == "-f":
        argv += ["-f", str(output_path)]
    elif output_arg == "--output-raw":
        argv += [output_arg]

    played = io.BytesIO()

    class FakePlayer:
        """Collects the audio that would go to ffplay."""

        def __init__(self, sample_rate: int) -> None:
            pass

        @staticmethod
        def is_available() -> bool:
            return True

        def __enter__(self) -> "FakePlayer":
            return self

        def __exit__(self, *args) -> None:
            pass

        def play(self, audio_bytes: bytes) -> None:
            played.write(audio_bytes)

    stdout = io.BytesIO()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", io.StringIO("This is a test.\nThis is another."))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(stdout))
    monkeypatch.setattr(piper_main, "AudioPlayer", FakePlayer)

    piper_main.main()

    if output_arg == "-f":
        with wave.open(str(output_path), "rb") as wav_input:
            num_samples = wav_input.getnframes()
    elif output_arg == "--output-raw":
        num_samples = len(stdout.getvalue()) // 2
    else:
        num_samples = len(played.getvalue()) // 2

    # Two one-second sentences of the test voice with half a second between them
    sample_rate = 22050
    assert num_samples == (2 * sample_rate) + (sample_rate // 2)


def test_sentence_silence_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --output-dir, silence goes between the sentences of each file."""
    from piper_tts.__main__ import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper",
            "-m",
            str(_TEST_VOICE),
            "--sentence-silence",
            "0.5",
            "--output-dir",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("This is a test. This is another.\nThis is a third.")
    )

    main()

    num_samples = []
    for wav_path in tmp_path.glob("*.wav"):
        with wave.open(str(wav_path), "rb") as wav_input:
            num_samples.append(wav_input.getnframes())

    sample_rate = 22050
    assert sorted(num_samples) == [sample_rate, (2 * sample_rate) + (sample_rate // 2)]


def test_output_dir_timestamps_are_unique(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lines get their own files even when the clock does not move between them."""
    from piper_tts import __main__ as piper_main

    # On Windows, time.monotonic_ns() ticks every ~16 ms, so short lines can
    # read the same value.
    monkeypatch.setattr(piper_main, "time", MagicMock(monotonic_ns=lambda: 1000))
    monkeypatch.setattr(
        sys, "argv", ["piper", "-m", str(_TEST_VOICE), "--output-dir", str(tmp_path)]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("One.\nTwo.\nThree."))

    piper_main.main()

    assert sorted(p.name for p in tmp_path.glob("*.wav")) == [
        "1000.wav",
        "1001.wav",
        "1002.wav",
    ]


def test_output_dir_text_naming_long_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line too long for a file name gets a shortened name instead of an error."""
    from piper_tts.__main__ import main

    line = " ".join(["This is a test."] * 20)
    assert len(line) > 255

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper",
            "-m",
            str(_TEST_VOICE),
            "--output-dir",
            str(tmp_path),
            "--output-dir-naming",
            "text",
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(line))

    main()

    # File names are limited to 255 bytes (UTF-16 code units on Windows)
    assert [p.name for p in tmp_path.glob("*.wav")] == [f"{line[:251]}.wav"]


@pytest.mark.parametrize("sentence_silence", [0.0, 0.15, 0.25])
def test_synthesize_wav_sentence_silence(sentence_silence: float) -> None:
    """SynthesisConfig.sentence_silence puts silence between sentences."""
    voice = PiperVoice.load(_TEST_VOICE)
    syn_config = SynthesisConfig(sentence_silence=sentence_silence)
    text = "This is a test. This is another test. This is a third test."

    with io.BytesIO() as wav_io:
        wav_output: wave.Wave_write = wave.open(wav_io, "wb")
        with wav_output:
            voice.synthesize_wav(text, wav_output, syn_config=syn_config)

        wav_io.seek(0)
        with wave.open(wav_io, "rb") as wav_input:
            num_samples = wav_input.getnframes()

    # Three one-second sentences of the test voice with whole samples of silence
    # between them
    sample_rate = voice.config.sample_rate
    assert num_samples == (3 * sample_rate) + (2 * int(sample_rate * sentence_silence))

    # synthesize still yields one chunk per sentence
    assert len(list(voice.synthesize(text, syn_config))) == 3


def test_synthesize_wav_sentence_silence_alignments() -> None:
    """Silence between sentences is aligned to PAD, so alignments match the audio."""
    voice = PiperVoice.load(_TEST_VOICE)
    syn_config = SynthesisConfig(sentence_silence=0.2)

    def phoneme_ids_to_audio(phoneme_ids, *args, **kwargs):
        # 256 samples per phoneme id
        return np.zeros(256 * len(phoneme_ids)), np.full(len(phoneme_ids), 256)

    with io.BytesIO() as wav_io:
        wav_output: wave.Wave_write = wave.open(wav_io, "wb")
        with wav_output, patch.object(
            voice, "phoneme_ids_to_audio", phoneme_ids_to_audio
        ):
            alignments = voice.synthesize_wav(
                "Test 1. Test 2.",
                wav_output,
                syn_config=syn_config,
                include_alignments=True,
            )

        wav_io.seek(0)
        with wave.open(wav_io, "rb") as wav_input:
            num_samples = wav_input.getnframes()

    assert alignments is not None
    phonemes = [alignment.phoneme for alignment in alignments]
    eos_idx = phonemes.index(EOS)
    assert phonemes[eos_idx : eos_idx + 3] == [EOS, PAD, BOS]
    assert alignments[eos_idx + 1].phoneme_ids == []
    assert alignments[eos_idx + 1].num_samples == int(voice.config.sample_rate * 0.2)
    assert sum(alignment.num_samples for alignment in alignments) == num_samples


def test_ar_tashkeel() -> None:
    """Test Arabic diacritization."""
    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.espeak_voice = "ar"

    phonemes_with_diacritics = "bismˌi ʔalllˈahi ʔarrrˈaħmanˌi ʔarrrˈaħiːm"
    phonemes_without_diacritics = "bˈismillˌaːh ʔˈarɹaħmˌaːn ʔarrˈaħiːm"

    # Diacritization is enabled by default
    phonemes = voice.phonemize("بسم الله الرحمن الرحيم")
    assert phonemes_with_diacritics == "".join(phonemes[0])

    # Disable diacritization
    voice.use_tashkeel = False
    phonemes = voice.phonemize("بسم الله الرحمن الرحيم")
    assert phonemes_without_diacritics == "".join(phonemes[0])


def test_raw_phonemes() -> None:
    """Test [[ phonemes block ]]."""
    voice = PiperVoice.load(_TEST_VOICE)
    phonemes = voice.phonemize("I am the [[ bˈætmæn ]] not [[bɹˈuːs wˈe‍ɪn]]")

    # Raw phonemes should not split sentences
    assert len(phonemes) == 1

    phonemes_str = "".join("".join(ps) for ps in phonemes)
    assert phonemes_str == "aɪɐm ðə bˈætmæn nˈɑːt bɹˈuːs wˈe‍ɪn"

    # Check if entire text is just phonemes
    phonemes = voice.phonemize("[[ bˈætmæn ɪz bɹˈuːs wˈe‍ɪn ]]")
    assert len(phonemes) == 1
    phonemes_str = "".join("".join(ps) for ps in phonemes)
    assert phonemes_str == "bˈætmæn ɪz bɹˈuːs wˈe‍ɪn"


def test_adjacent_raw_phonemes() -> None:
    """Two raw blocks share the word boundary between them."""
    voice = PiperVoice.load(_TEST_VOICE)
    assert voice.phonemize("[[a]] [[b]]") == voice.phonemize("[[a b]]")
    assert voice.phonemize("[[a]][[b]]") == voice.phonemize("[[ab]]")


def test_raw_phonemes_match_espeak() -> None:
    """Test that [[ raw phonemes ]] are split like espeak-ng output."""
    voice = PiperVoice.load(_TEST_VOICE)

    # Ligatures and ASCII lookalikes are replaced with what espeak-ng writes
    assert voice.phonemize("[[ 'stoʊnhɛnʤ ]]") == voice.phonemize("[[ ˈstoʊnhɛndʒ ]]")
    assert voice.phonemize("[[ ʧˈɜːʧ gˈʊd ]]") == voice.phonemize("church good")
    assert voice.phonemize("[[ ʦ ʣ ʥ ʨ ]]") == [list("ts dz dʑ tɕ")]

    # Precomposed characters are decomposed into separate phonemes
    assert voice.phonemize("[[ ã ]]") == [["a", "̃"]]

    # Vowel clusters are merged
    voice.config.vowel_clusters = EN_US_VOWEL_CLUSTERS
    assert voice.phonemize("[[ nˈoʊ ]]") == voice.phonemize("no")


def test_synthesize_alignment() -> None:
    """Test synthesis with phoneme alignments."""
    alignments = [
        [  # Test 1.
            256,
            256,
            512,
            256,
            768,
            512,
            512,
            256,
            256,
            512,
            768,
            768,
            256,
            1280,
            1024,
            512,
            1280,
            1024,
            512,
            768,
            1536,
            512,
            768,
            768,
            768,
        ],
        [  # Test 2.
            512,
            256,
            768,
            256,
            768,
            256,
            1024,
            256,
            768,
            256,
            512,
            256,
            1024,
            512,
            512,
            256,
            1792,
            768,
            512,
            1024,
            512,
            1024,
            1280,
            2048,
            1280,
        ],
    ]

    voice = PiperVoice.load(_TEST_VOICE)
    original_phoneme_ids_to_audio = voice.phoneme_ids_to_audio
    alignments_idx = 0

    def phoneme_ids_to_audio(self, phoneme_ids, **kwargs):
        nonlocal alignments_idx
        kwargs["include_alignments"] = False
        audio = original_phoneme_ids_to_audio(self, phoneme_ids, **kwargs)
        audio_alignments = alignments[alignments_idx]
        alignments_idx += 1

        return audio, audio_alignments

    with patch.object(voice, "phoneme_ids_to_audio", phoneme_ids_to_audio):
        audio_chunks = list(voice.synthesize("Test 1. Test 2."))

    assert len(audio_chunks) == 2  # 1 chunk per sentence

    assert audio_chunks[0].phonemes == [
        "t",
        "ˈ",
        "ɛ",
        "s",
        "t",
        " ",
        "w",
        "ˈ",
        "ʌ",
        "n",
        ".",
    ]
    assert audio_chunks[0].phoneme_ids == [
        1,
        0,
        32,
        0,
        120,
        0,
        61,
        0,
        31,
        0,
        32,
        0,
        3,
        0,
        35,
        0,
        120,
        0,
        102,
        0,
        26,
        0,
        10,
        0,
        2,
    ]
    assert audio_chunks[1].phonemes == [
        "t",
        "ˈ",
        "ɛ",
        "s",
        "t",
        " ",
        "t",
        "ˈ",
        "u",
        "ː",
        ".",
    ]
    assert audio_chunks[1].phoneme_ids == [
        1,
        0,
        32,
        0,
        120,
        0,
        61,
        0,
        31,
        0,
        32,
        0,
        3,
        0,
        32,
        0,
        120,
        0,
        33,
        0,
        122,
        0,
        10,
        0,
        2,
    ]

    # Check alignments (assumes each phoneme is 1 id + pad)
    assert len(audio_chunks) == len(alignments)
    for chunk_idx, chunk in enumerate(audio_chunks):
        assert chunk.phoneme_id_samples is not None
        assert chunk.phoneme_alignments is not None

        expected_alignments = alignments[chunk_idx]
        assert len(expected_alignments) == len(chunk.phoneme_id_samples)

        phonemes = [BOS] + chunk.phonemes + [EOS]
        assert len(phonemes) == len(chunk.phoneme_alignments)
        alignment_idx = 0
        for phoneme_idx, phoneme in enumerate(phonemes):
            actual_alignment = chunk.phoneme_alignments[phoneme_idx]
            assert actual_alignment.phoneme == phoneme

            expected_samples = expected_alignments[alignment_idx]
            expected_ids = [chunk.phoneme_ids[alignment_idx]]
            alignment_idx += 1
            if phoneme != EOS:
                # PAD
                expected_samples += expected_alignments[alignment_idx]
                expected_ids.append(0)  # pad
                alignment_idx += 1

            assert actual_alignment.num_samples == expected_samples
            assert actual_alignment.phoneme_ids == expected_ids


def test_synthesize_alignment_missing_phoneme() -> None:
    """Test that a phoneme missing from the id map doesn't break alignments."""
    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.phoneme_id_map = {
        p: ids for p, ids in voice.config.phoneme_id_map.items() if p != "̃"
    }

    def phoneme_ids_to_audio(phoneme_ids, *args, **kwargs):
        # 256 samples per phoneme id
        return np.zeros(256 * len(phoneme_ids)), np.full(len(phoneme_ids), 256)

    with patch.object(voice, "phonemize", return_value=[["a", "̃", "b"]]):
        with patch.object(voice, "phoneme_ids_to_audio", phoneme_ids_to_audio):
            audio_chunks = list(voice.synthesize("ãb", include_alignments=True))

    assert len(audio_chunks) == 1
    chunk = audio_chunks[0]

    # The tilde is skipped along with its PAD
    assert chunk.phoneme_ids == [1, 0, 14, 0, 15, 0, 2]

    assert chunk.phoneme_alignments is not None
    assert [
        (a.phoneme, list(a.phoneme_ids), a.num_samples)
        for a in chunk.phoneme_alignments
    ] == [
        (BOS, [1, 0], 512),
        ("a", [14, 0], 512),
        ("̃", [], 0),
        ("b", [15, 0], 512),
        (EOS, [2], 256),
    ]


def test_synthesize_alignment_pinyin() -> None:
    """Test phoneme alignments for pinyin voices with group-end padding."""
    phonemize_chinese = pytest.importorskip("piper_tts.phonemize_chinese")
    id_map = phonemize_chinese.PHONEME_TO_ID

    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.phoneme_type = PhonemeType.PINYIN
    voice.config.phoneme_id_map = id_map

    def phoneme_ids_to_audio(phoneme_ids, *args, **kwargs):
        return np.zeros(256 * len(phoneme_ids)), np.full(len(phoneme_ids), 256)

    phonemes = ["n", "i", "3", "h", "ao", "3", "。"]
    with patch.object(voice, "phonemize", return_value=[phonemes]):
        with patch.object(voice, "phoneme_ids_to_audio", phoneme_ids_to_audio):
            audio_chunks = list(voice.synthesize("你好。", include_alignments=True))

    assert len(audio_chunks) == 1
    chunk = audio_chunks[0]
    assert chunk.phoneme_ids == [
        *id_map[BOS],
        *id_map["n"],
        *id_map["i"],
        *id_map["3"],
        *id_map[PAD],
        *id_map["h"],
        *id_map["ao"],
        *id_map["3"],
        *id_map[PAD],
        *id_map["。"],
        *id_map[PAD],
        *id_map[EOS],
    ]

    assert chunk.phoneme_alignments is not None
    assert [
        (a.phoneme, list(a.phoneme_ids), a.num_samples)
        for a in chunk.phoneme_alignments
    ] == [
        (BOS, list(id_map[BOS]), 256),
        ("n", list(id_map["n"]), 256),
        ("i", list(id_map["i"]), 256),
        ("3", [*id_map["3"], *id_map[PAD]], 512),
        ("h", list(id_map["h"]), 256),
        ("ao", list(id_map["ao"]), 256),
        ("3", [*id_map["3"], *id_map[PAD]], 512),
        ("。", [*id_map["。"], *id_map[PAD]], 512),
        (EOS, list(id_map[EOS]), 256),
    ]


def test_synthesize_alignment_pinyin_missing_phoneme() -> None:
    """Test pinyin alignments when a phoneme is absent from the id map."""
    phonemize_chinese = pytest.importorskip("piper_tts.phonemize_chinese")
    id_map = {p: ids for p, ids in phonemize_chinese.PHONEME_TO_ID.items() if p != "?"}

    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.phoneme_type = PhonemeType.PINYIN
    voice.config.phoneme_id_map = id_map

    def phoneme_ids_to_audio(phoneme_ids, *args, **kwargs):
        return np.zeros(256 * len(phoneme_ids)), np.full(len(phoneme_ids), 256)

    with patch.object(voice, "phonemize", return_value=[["n", "i", "3", "?"]]):
        with patch.object(voice, "phoneme_ids_to_audio", phoneme_ids_to_audio):
            audio_chunks = list(voice.synthesize("你?", include_alignments=True))

    assert len(audio_chunks) == 1
    chunk = audio_chunks[0]
    assert chunk.phoneme_alignments is not None
    assert [
        (a.phoneme, list(a.phoneme_ids), a.num_samples)
        for a in chunk.phoneme_alignments
    ] == [
        (BOS, list(id_map[BOS]), 256),
        ("n", list(id_map["n"]), 256),
        ("i", list(id_map["i"]), 256),
        ("3", [*id_map["3"], *id_map[PAD]], 512),
        ("?", [], 0),
        (EOS, list(id_map[EOS]), 256),
    ]


@pytest.mark.parametrize("name", [None, "w_ceil"])
def test_add_alignment_output(name: Optional[str]) -> None:
    """Mark the Ceil tensor as an output by name or by autodetection."""
    onnx = pytest.importorskip("onnx")
    from piper_tts.patch_voice_with_alignment import add_alignment_output

    model = onnx.parser.parse_model(
        """
        <ir_version: 8, opset_import: ["": 15]>
        agraph (float[N] input) => (float[N] output) {
            w_ceil = Ceil(input)
            output = Identity(w_ceil)
        }
        """
    )
    assert [o.name for o in model.graph.output] == ["output"]

    tensor_name = add_alignment_output(model, name)
    assert tensor_name == "w_ceil"
    assert [o.name for o in model.graph.output] == ["output", "w_ceil"]


def test_add_alignment_output_errors() -> None:
    """Test errors when no Ceil tensor exists or it is already an output."""
    onnx = pytest.importorskip("onnx")
    from piper_tts.patch_voice_with_alignment import add_alignment_output

    # No Ceil node
    no_ceil = onnx.parser.parse_model(
        """
        <ir_version: 8, opset_import: ["": 15]>
        agraph (float[N] input) => (float[N] output) {
            output = Identity(input)
        }
        """
    )
    with pytest.raises(ValueError):
        add_alignment_output(no_ceil)

    # Tensor already marked as an output
    with pytest.raises(ValueError):
        add_alignment_output(no_ceil, tensor_name="output")


def test_patch_alignment_unknown_tensor_preserves_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An incorrect tensor name must not overwrite a working voice."""
    onnx = pytest.importorskip("onnx")
    from piper_tts.patch_voice_with_alignment import main

    model_path = tmp_path / "voice.onnx"
    _make_ceil_model(onnx, model_path)
    before = model_path.read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["patch", str(model_path), "--tensor-name", "not_a_tensor"]
    )

    assert main() == 1
    assert model_path.read_bytes() == before


def test_load_include_alignments_in_memory(tmp_path: Path) -> None:
    """Test patching an unpatched model in memory at load time."""
    onnx = pytest.importorskip("onnx")
    model_path = tmp_path / "ceil_voice.onnx"
    _make_ceil_model(onnx, model_path)
    shutil.copy(_TEST_CONFIG, f"{model_path}.json")

    # Without alignments: single (unpatched) output
    voice = PiperVoice.load(model_path)
    assert [o.name for o in voice.session.get_outputs()] == ["output"]

    # With alignments: Ceil tensor is exposed as an extra output
    voice = PiperVoice.load(model_path, include_alignments=True)
    assert [o.name for o in voice.session.get_outputs()] == ["output", "w_ceil"]

    # The on-disk model is left unpatched
    on_disk = onnx.load(str(model_path))
    assert [o.name for o in on_disk.graph.output] == ["output"]


def test_load_include_alignments_no_ceil() -> None:
    """Test that loading falls back gracefully when there is no Ceil tensor."""
    # The test voice has no Ceil tensor, so alignments cannot be added.
    voice = PiperVoice.load(_TEST_VOICE, include_alignments=True)
    assert [o.name for o in voice.session.get_outputs()] == ["output"]


# -----------------------------------------------------------------------------


def _make_ceil_model(onnx, path: Path) -> None:
    """Write a minimal ONNX model with a Ceil node (unpatched, single output)."""
    helper = onnx.helper
    TensorProto = onnx.TensorProto

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None])
    ceil_node = helper.make_node("Ceil", ["input"], ["w_ceil"])
    identity_node = helper.make_node("Identity", ["w_ceil"], ["output"])
    graph = helper.make_graph([ceil_node, identity_node], "ceil_graph", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_phonemize_with_vowel_clusters() -> None:
    """Test phonemizing with vowel clusters."""
    voice = PiperVoice.load(_TEST_VOICE)
    voice.config.vowel_clusters = EN_US_VOWEL_CLUSTERS

    phonemes = voice.phonemize("my cow toy day no")
    assert phonemes == [
        [
            "m",
            "aɪ",
            " ",
            "k",
            "ˈ",
            "aʊ",
            " ",
            "t",
            "ˈ",
            "ɔɪ",
            " ",
            "d",
            "ˈ",
            "eɪ",
            " ",
            "n",
            "ˈ",
            "oʊ",
        ],
    ]

    phoneme_ids = [voice.phonemes_to_ids(ps) for ps in phonemes]
    assert phoneme_ids == [
        [
            1,
            0,
            25,
            0,
            161,
            0,
            3,
            0,
            23,
            0,
            120,
            0,
            162,
            0,
            3,
            0,
            32,
            0,
            120,
            0,
            163,
            0,
            3,
            0,
            17,
            0,
            120,
            0,
            164,
            0,
            3,
            0,
            26,
            0,
            120,
            0,
            165,
            0,
            2,
        ]
    ]


def test_training_phonemize_matches_inference_with_vowel_clusters() -> None:
    """Training data prep must merge vowel clusters exactly like inference does.

    Guards against the config recording clusters while the training-side
    phonemizer leaves them unmerged (which would make the trained voice emit
    diphthong ids it never saw during training).
    """
    import json

    dataset = pytest.importorskip("piper_tts.train.vits.dataset")
    VitsDataModule = dataset.VitsDataModule

    data_module = VitsDataModule(
        csv_path="dataset.csv",
        cache_dir="cache",
        espeak_voice="en-us",
        config_path="config.json",
        voice_name="test",
        vowel_clusters=json.dumps([list(vc) for vc in EN_US_VOWEL_CLUSTERS]),
    )

    # JSON arg is parsed into the same set used at inference time.
    assert data_module.vowel_clusters == EN_US_VOWEL_CLUSTERS

    text = "my cow toy day no"
    phonemizer = EspeakPhonemizer()
    train_phonemes = phonemizer.phonemize(
        "en-us", text, vowel_clusters=data_module.vowel_clusters
    )
    infer_phonemes = phonemizer.phonemize(
        "en-us", text, vowel_clusters=EN_US_VOWEL_CLUSTERS
    )
    assert train_phonemes == infer_phonemes
