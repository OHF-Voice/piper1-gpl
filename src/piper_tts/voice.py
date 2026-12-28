"""Phonemization and synthesis for Piper."""

import contextlib
import itertools
import json
import logging
import re
import sys
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import onnxruntime

from .config import PhonemeType, PiperConfig, SynthesisConfig
from .const import BOS, EOS, PAD
from .phoneme_ids import DEFAULT_PHONEME_ID_MAP, phonemes_to_ids
from .phonemize_espeak import (
    ESPEAK_DATA_DIR,
    ESPEAK_LOCK,
    EspeakPhonemizer,
    split_raw_phonemes,
)
from .tashkeel import TashkeelDiacritizer

_ESPEAK_PHONEMIZER: Optional[EspeakPhonemizer] = None
# One lock for every espeak-ng caller in the process (see phonemize_espeak).
_ESPEAK_PHONEMIZER_LOCK = ESPEAK_LOCK

_DEFAULT_SYNTHESIS_CONFIG = SynthesisConfig()
_MAX_WAV_VALUE = 32767.0
_PHONEME_BLOCK_PATTERN = re.compile(r"(\[\[.*?\]\])")

# One punctuation mark right after a [[ raw phonemes ]] block, as espeak-ng
# reports clause terminators. Runs such as "..." are left to espeak-ng.
_RAW_BLOCK_PUNCTUATION_PATTERN = re.compile(r"^ *([.!?,:;])(?![.!?,:;…])")
_SENTENCE_END_PUNCTUATION = {".", "!", "?"}

_LOGGER = logging.getLogger(__name__)


def _preload_cuda_libraries() -> None:
    """Load CUDA and cuDNN from the nvidia-* pip packages, when installed.

    The CUDA provider doesn't look for them in site-packages by itself.
    onnxruntime reports problems here with print(), so that goes to stderr,
    where it can't mix with audio written to stdout.
    """
    preload_dlls = getattr(onnxruntime, "preload_dlls", None)
    if preload_dlls is None:
        # onnxruntime < 1.21
        return

    try:
        with contextlib.redirect_stdout(sys.stderr):
            preload_dlls()
    except Exception:  # pylint: disable=broad-exception-caught
        _LOGGER.debug("Failed to preload CUDA libraries", exc_info=True)


def _cuda_run_options(
    session: onnxruntime.InferenceSession,
) -> Optional[onnxruntime.RunOptions]:
    """Run options that give the CUDA arena's free memory back after each run.

    The arena grows to fit the longest utterance and otherwise keeps that
    memory for the life of the session.
    """
    try:
        if "CUDAExecutionProvider" not in session.get_providers():
            return None

        cuda_options = session.get_provider_options().get("CUDAExecutionProvider", {})
        device_id = cuda_options.get("device_id", "0")
    except Exception:  # pylint: disable=broad-exception-caught
        return None

    run_options = onnxruntime.RunOptions()
    run_options.add_run_config_entry(
        "memory.enable_memory_arena_shrinkage", f"gpu:{device_id}"
    )
    return run_options


@dataclass
class PhonemeAlignment:
    phoneme: str
    phoneme_ids: Sequence[int]
    num_samples: int


@dataclass
class AudioChunk:
    """Chunk of raw audio."""

    sample_rate: int
    """Rate of chunk samples in Hertz."""

    sample_width: int
    """Width of chunk samples in bytes."""

    sample_channels: int
    """Number of channels in chunk samples."""

    audio_float_array: np.ndarray
    """Audio data as float numpy array in [-1, 1]."""

    phonemes: list[str]
    """Phonemes that produced this audio chunk."""

    phoneme_ids: list[int]
    """Phoneme ids that produced this audio chunk."""

    phoneme_id_samples: Optional[np.ndarray] = None
    """Number of audio samples for each phoneme id (alignments).

    Only available for supported voice models.
    """

    phoneme_alignments: Optional[list[PhonemeAlignment]] = None
    """Alignments between phonemes and audio samples."""

    # ---

    _audio_int16_array: Optional[np.ndarray] = None
    _audio_int16_bytes: Optional[bytes] = None
    _phoneme_alignments: Optional[list[PhonemeAlignment]] = None

    @property
    def audio_int16_array(self) -> np.ndarray:
        """
        Get audio as an int16 numpy array.

        :return: Audio data as int16 numpy array.
        """
        if self._audio_int16_array is None:
            self._audio_int16_array = np.clip(
                self.audio_float_array * _MAX_WAV_VALUE, -_MAX_WAV_VALUE, _MAX_WAV_VALUE
            ).astype(np.int16)

        return self._audio_int16_array

    @property
    def audio_int16_bytes(self) -> bytes:
        """
        Get audio as 16-bit PCM bytes.

        :return: Audio data as signed 16-bit sample bytes.
        """
        return self.audio_int16_array.tobytes()


def _with_sentence_silence(
    audio_chunks: Iterable[AudioChunk], syn_config: SynthesisConfig
) -> Iterable[AudioChunk]:
    """Put syn_config.sentence_silence seconds of silence between audio chunks.

    The silence is a chunk of its own. When the chunk after it has alignments,
    the silence is aligned to a "_" phoneme so that alignments still add up to
    the audio.
    """
    for i, audio_chunk in enumerate(audio_chunks):
        if (i > 0) and (syn_config.sentence_silence > 0):
            # Whole samples, so that 16-bit audio never gets a half sample (#253)
            num_samples = int(audio_chunk.sample_rate * syn_config.sentence_silence)
            yield AudioChunk(
                sample_rate=audio_chunk.sample_rate,
                sample_width=audio_chunk.sample_width,
                sample_channels=audio_chunk.sample_channels,
                audio_float_array=np.zeros(num_samples, dtype=np.float32),
                phonemes=[],
                phoneme_ids=[],
                phoneme_alignments=(
                    [
                        PhonemeAlignment(
                            phoneme=PAD, phoneme_ids=[], num_samples=num_samples
                        )
                    ]
                    if audio_chunk.phoneme_alignments is not None
                    else None
                ),
            )

        yield audio_chunk


@dataclass
class PiperVoice:
    """A voice for Piper."""

    session: onnxruntime.InferenceSession
    """ONNX session."""

    config: PiperConfig
    """Piper voice configuration."""

    espeak_data_dir: Path = ESPEAK_DATA_DIR
    """Path to espeak-ng data directory."""

    download_dir: Path = Path.cwd()
    """Path to download resources."""

    # For Arabic text only
    use_tashkeel: bool = True
    tashkeel_diacritizier: Optional[TashkeelDiacritizer] = None
    taskeen_threshold: Optional[float] = 0.8

    def __post_init__(self) -> None:
        self._run_options = _cuda_run_options(self.session)

    @staticmethod
    def load(
        model_path: Union[str, Path],
        config_path: Optional[Union[str, Path]] = None,
        use_cuda: bool = False,
        espeak_data_dir: Union[str, Path] = ESPEAK_DATA_DIR,
        download_dir: Optional[Union[str, Path]] = None,
        include_alignments: bool = False,
    ) -> "PiperVoice":
        """
        Load an ONNX model and config.

        :param model_path: Path to ONNX voice model.
        :param config_path: Path to JSON voice config (defaults to model_path + ".json").
        :param use_cuda: True if CUDA (GPU) should be used instead of CPU.
        :param espeak_data_dir: Path to espeak-ng data dir (defaults to internal data).
        :param download_dir: Path to download resources (defaults to current directory).
        :param include_alignments: If True, patch the model in memory (requires the
            onnx package) so phoneme/audio alignments are available even if the model
            file has not been patched with piper_tts.patch_voice_with_alignment.
        :return: Voice object.
        """
        if config_path is None:
            config_path = f"{model_path}.json"
            _LOGGER.debug("Guessing voice config path: %s", config_path)

        with open(config_path, "r", encoding="utf-8") as config_file:
            config_dict = json.load(config_file)

        providers: list[Union[str, tuple[str, dict[str, Any]]]]
        if use_cuda:
            _preload_cuda_libraries()
            providers = [
                (
                    "CUDAExecutionProvider",
                    {"cudnn_conv_algo_search": "HEURISTIC"},
                )
            ]
            _LOGGER.debug("Using CUDA")
        else:
            providers = ["CPUExecutionProvider"]

        if download_dir is None:
            download_dir = Path.cwd()

        # By default, load the model directly from its path. To expose alignments
        # without writing a patched model to disk, load and patch the model in
        # memory and hand the serialized bytes to onnxruntime.
        model_or_path: Union[str, bytes] = str(model_path)
        if include_alignments:
            try:
                import onnx

                from .patch_voice_with_alignment import add_alignment_output

                model = onnx.load(str(model_path))
                tensor_name = add_alignment_output(model)
                model_or_path = model.SerializeToString()
                _LOGGER.debug(
                    "Patched model in memory for alignments (tensor=%s)", tensor_name
                )
            except ImportError:
                _LOGGER.warning(
                    "The onnx package is required for include_alignments. "
                    "Install it with: pip install piper-tts[alignment]"
                )
            except ValueError as error:
                # Tensor not found or model already patched: use it as-is.
                _LOGGER.debug("Not patching model for alignments: %s", error)

        return PiperVoice(
            config=PiperConfig.from_dict(config_dict),
            session=onnxruntime.InferenceSession(
                model_or_path,
                sess_options=onnxruntime.SessionOptions(),
                providers=providers,
            ),
            espeak_data_dir=Path(espeak_data_dir),
            download_dir=Path(download_dir),
        )

    def phonemize(self, text: str) -> list[list[str]]:
        """
        Text to phonemes grouped by sentence.

        :param text: Text to phonemize.
        :return: List of phonemes for each sentence.
        """
        global _ESPEAK_PHONEMIZER

        if self.config.phoneme_type == PhonemeType.TEXT:
            # Phonemes = codepoints
            return [list(unicodedata.normalize("NFD", text))]

        if self.config.phoneme_type == PhonemeType.PINYIN:
            from .phonemize_chinese import ChinesePhonemizer

            # Use g2pW-based phonemizer
            phonemizer = getattr(self, "_chinese_phonemizer", None)
            if phonemizer is None:
                phonemizer = ChinesePhonemizer(self.download_dir / "g2pW")
                setattr(self, "_chinese_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type == PhonemeType.HEBREW:
            from .phonemize_hebrew import HebrewPhonemizer

            # Nakdimon (niqqud) + rule-based IPA G2P
            phonemizer = getattr(self, "_hebrew_phonemizer", None)
            if phonemizer is None:
                phonemizer = HebrewPhonemizer()
                setattr(self, "_hebrew_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type == PhonemeType.JAPANESE:
            from .phonemize_japanese import JapanesePhonemizer

            # OpenJTalk -> IPA + pitch accent (default IPA id map)
            phonemizer = getattr(self, "_japanese_phonemizer", None)
            if phonemizer is None:
                phonemizer = JapanesePhonemizer()
                setattr(self, "_japanese_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type == PhonemeType.THAI:
            from .phonemize_thai import ThaiPhonemizer

            # TLTK segmentation + G2P -> IPA + tone digits (default IPA id map)
            phonemizer = getattr(self, "_thai_phonemizer", None)
            if phonemizer is None:
                phonemizer = ThaiPhonemizer()
                setattr(self, "_thai_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type == PhonemeType.LITHUANIAN:
            from .phonemize_lithuanian import LithuanianPhonemizer

            # espeak-ng IPA + pitch accent from a stress dictionary
            phonemizer = getattr(self, "_lithuanian_phonemizer", None)
            if phonemizer is None:
                phonemizer = LithuanianPhonemizer(espeak_data_dir=self.espeak_data_dir)
                setattr(self, "_lithuanian_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type == PhonemeType.RULES:
            from .phonemize_rules import RulesPhonemizer

            # Grapheme rule table; espeak.voice names the language (xh, st, tn)
            phonemizer = getattr(self, "_rules_phonemizer", None)
            if phonemizer is None:
                phonemizer = RulesPhonemizer(self.config.espeak_voice)
                setattr(self, "_rules_phonemizer", phonemizer)

            return phonemizer.phonemize(text)

        if self.config.phoneme_type != PhonemeType.ESPEAK:
            raise ValueError(f"Unexpected phoneme type: {self.config.phoneme_type}")

        phonemes: list[list[str]] = []
        text_parts = _PHONEME_BLOCK_PATTERN.split(text)
        prev_raw_phonemes = False
        for i, text_part in enumerate(text_parts):
            if text_part.startswith("[["):
                prev_raw_phonemes = True

                # Phonemes
                if not phonemes:
                    # Start new sentence
                    phonemes.append([])

                # A preceding raw block may have added this separator already,
                # and a sentence never starts with one.
                if (
                    (i > 0)
                    and text_parts[i - 1].endswith(" ")
                    and phonemes[-1]
                    and phonemes[-1][-1:] != [" "]
                ):
                    phonemes[-1].append(" ")

                phonemes[-1].extend(
                    split_raw_phonemes(
                        text_part[2:-2].strip(),
                        vowel_clusters=self.config.vowel_clusters,
                    )
                )

                if (i < (len(text_parts)) - 1) and (text_parts[i + 1].startswith(" ")):
                    phonemes[-1].append(" ")

                continue

            if prev_raw_phonemes and phonemes and phonemes[-1]:
                # espeak-ng drops punctuation that has no word before it, and
                # reads a lone "!" as the word "exclamation". So punctuation
                # right after a raw block is added here, the way
                # EspeakPhonemizer adds clause terminators.
                punctuation_match = _RAW_BLOCK_PUNCTUATION_PATTERN.match(text_part)
                if punctuation_match is not None:
                    punctuation = punctuation_match.group(1)
                    if phonemes[-1][-1:] == [" "]:
                        phonemes[-1].pop()

                    phonemes[-1].append(punctuation)
                    if punctuation in _SENTENCE_END_PUNCTUATION:
                        # Start new sentence
                        phonemes.append([])
                    else:
                        phonemes[-1].append(" ")

                    text_part = text_part[punctuation_match.end() :]

            # Arabic diacritization
            if (self.config.espeak_voice == "ar") and self.use_tashkeel:
                if self.tashkeel_diacritizier is None:
                    self.tashkeel_diacritizier = TashkeelDiacritizer()

                text_part = self.tashkeel_diacritizier(
                    text_part, taskeen_threshold=self.taskeen_threshold
                )

            with _ESPEAK_PHONEMIZER_LOCK:
                if _ESPEAK_PHONEMIZER is None:
                    _ESPEAK_PHONEMIZER = EspeakPhonemizer(self.espeak_data_dir)

                text_part_phonemes = _ESPEAK_PHONEMIZER.phonemize(
                    self.config.espeak_voice,
                    text_part,
                    vowel_clusters=self.config.vowel_clusters,
                )

                if prev_raw_phonemes and text_part_phonemes:
                    # Add to previous block of phonemes first if it came from [[ raw phonemes]]
                    phonemes[-1].extend(text_part_phonemes[0])
                    text_part_phonemes = text_part_phonemes[1:]

                phonemes.extend(text_part_phonemes)

            prev_raw_phonemes = False

        if phonemes and (not phonemes[-1]):
            # Remove empty phonemes
            phonemes.pop()

        return phonemes

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        """
        Phonemes to ids.

        :param phonemes: List of phonemes.
        :return: List of phoneme ids.
        """

        if self.config.phoneme_type == PhonemeType.PINYIN:
            from .phonemize_chinese import phonemes_to_ids as chinese_phonemes_to_ids

            return chinese_phonemes_to_ids(phonemes, self.config.phoneme_id_map)

        return phonemes_to_ids(phonemes, self.config.phoneme_id_map)

    def synthesize(
        self,
        text: str,
        syn_config: Optional[SynthesisConfig] = None,
        include_alignments: bool = False,
    ) -> Iterable[AudioChunk]:
        """
        Synthesize one audio chunk per sentence from from text.

        :param text: Text to synthesize.
        :param syn_config: Synthesis configuration.
        :param include_alignments: If True and the model supports it, include phoneme/audio alignments.
        """
        if syn_config is None:
            syn_config = _DEFAULT_SYNTHESIS_CONFIG

        sentence_phonemes = self.phonemize(text)
        _LOGGER.debug("text=%s, phonemes=%s", text, sentence_phonemes)

        for phonemes in sentence_phonemes:
            if not phonemes:
                continue

            phoneme_ids = self.phonemes_to_ids(phonemes)

            phoneme_id_samples: Optional[np.ndarray] = None
            audio_result = self.phoneme_ids_to_audio(
                phoneme_ids, syn_config, include_alignments=include_alignments
            )
            if isinstance(audio_result, tuple):
                # Audio + alignments
                audio, phoneme_id_samples = audio_result
            else:
                # Audio only
                audio = audio_result

            if syn_config.normalize_audio:
                max_val = np.max(np.abs(audio))
                if max_val < 1e-8:
                    # Prevent division by zero
                    audio = np.zeros_like(audio)
                else:
                    audio = audio / max_val

            if syn_config.volume != 1.0:
                audio = audio * syn_config.volume

            audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

            phoneme_alignments: Optional[list[PhonemeAlignment]] = None
            if (phoneme_id_samples is not None) and (
                len(phoneme_id_samples) == len(phoneme_ids)
            ):
                # Create phoneme/audio alignments by determining the phoneme ids
                # produced by each phoneme (including the next PAD), and then
                # summing the audio sample counts for those phoneme ids.
                group_end_phonemes: Optional[set[str]] = None
                if self.config.phoneme_type == PhonemeType.PINYIN:
                    from .phonemize_chinese import GROUP_END_PHONEMES, PHONEME_TO_ID

                    group_end_phonemes = GROUP_END_PHONEMES
                    phoneme_id_map: Mapping[str, Sequence[int]] = (
                        self.config.phoneme_id_map or PHONEME_TO_ID
                    )
                else:
                    phoneme_id_map = (
                        self.config.phoneme_id_map or DEFAULT_PHONEME_ID_MAP
                    )

                pad_ids = phoneme_id_map.get(PAD, [])
                phoneme_id_idx = 0
                phoneme_alignments = []
                alignment_failed = False
                for phoneme in itertools.chain([BOS], phonemes, [EOS]):
                    expected_ids = phoneme_id_map.get(phoneme, [])

                    ids_to_check: Sequence[int]
                    if phoneme not in phoneme_id_map:
                        # phonemes_to_ids skips it (and its PAD) with a warning
                        ids_to_check = []
                    elif (
                        phoneme in group_end_phonemes
                        if group_end_phonemes is not None
                        else phoneme != EOS
                    ):
                        ids_to_check = list(itertools.chain(expected_ids, pad_ids))
                    else:
                        ids_to_check = expected_ids

                    start_phoneme_id_idx = phoneme_id_idx
                    for phoneme_id in ids_to_check:
                        if phoneme_id_idx >= len(phoneme_ids):
                            # Ran out of phoneme ids
                            alignment_failed = True
                            break

                        if phoneme_id != phoneme_ids[phoneme_id_idx]:
                            # Bad alignment
                            alignment_failed = True
                            break

                        phoneme_id_idx += 1

                    if alignment_failed:
                        break

                    phoneme_alignments.append(
                        PhonemeAlignment(
                            phoneme=phoneme,
                            phoneme_ids=ids_to_check,
                            num_samples=sum(
                                phoneme_id_samples[start_phoneme_id_idx:phoneme_id_idx]
                            ),
                        )
                    )

                if alignment_failed:
                    phoneme_alignments = None
                    _LOGGER.debug("Phoneme alignment failed")

            yield AudioChunk(
                sample_rate=self.config.sample_rate,
                sample_width=2,
                sample_channels=1,
                audio_float_array=audio,
                phonemes=phonemes,
                phoneme_ids=phoneme_ids,
                phoneme_id_samples=phoneme_id_samples,
                phoneme_alignments=phoneme_alignments,
            )

    def synthesize_wav(
        self,
        text: str,
        wav_file: wave.Wave_write,
        syn_config: Optional[SynthesisConfig] = None,
        set_wav_format: bool = True,
        include_alignments: bool = False,
    ) -> Optional[list[PhonemeAlignment]]:
        """
        Synthesize and write WAV audio from text.

        :param text: Text to synthesize.
        :param wav_file: WAV file writer.
        :param syn_config: Synthesis configuration (sentence_silence puts silence between sentences).
        :param set_wav_format: True if the WAV format should be set automatically.
        :param include_alignments: If True and the model supports it, return phoneme/audio alignments.

        :return: Phoneme/audio alignments if include_alignments is True, otherwise None.
        """
        if syn_config is None:
            syn_config = _DEFAULT_SYNTHESIS_CONFIG

        if set_wav_format:
            # Set the format before synthesizing so that text without any
            # speech still produces a valid (empty) WAV file.
            wav_file.setframerate(self.config.sample_rate)
            wav_file.setsampwidth(2)
            wav_file.setnchannels(1)

        alignments: list[PhonemeAlignment] = []
        for audio_chunk in _with_sentence_silence(
            self.synthesize(
                text, syn_config=syn_config, include_alignments=include_alignments
            ),
            syn_config,
        ):
            wav_file.writeframes(audio_chunk.audio_int16_bytes)

            if include_alignments and audio_chunk.phoneme_alignments:
                alignments.extend(audio_chunk.phoneme_alignments)

        if include_alignments:
            return alignments

        return None

    def phoneme_ids_to_audio(
        self,
        phoneme_ids: list[int],
        syn_config: Optional[SynthesisConfig] = None,
        include_alignments: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        Synthesize raw audio from phoneme ids.

        :param phoneme_ids: List of phoneme ids.
        :param syn_config: Synthesis configuration.
        :param include_alignments: Return samples per phoneme id if True.
        :return: Audio float numpy array from voice model (unnormalized, in range [-1, 1]).

        If include_alignments is True and the voice model supports it, the return
        value will be a tuple instead with (audio, phoneme_id_samples) where
        phoneme_id_samples contains the number of audio samples per phoneme id.
        """
        if syn_config is None:
            syn_config = _DEFAULT_SYNTHESIS_CONFIG

        speaker_id = syn_config.speaker_id
        length_scale = syn_config.length_scale
        noise_scale = syn_config.noise_scale
        noise_w_scale = syn_config.noise_w_scale

        if length_scale is None:
            length_scale = self.config.length_scale

        if noise_scale is None:
            noise_scale = self.config.noise_scale

        if noise_w_scale is None:
            noise_w_scale = self.config.noise_w_scale

        phoneme_ids_array = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
        phoneme_ids_lengths = np.array([phoneme_ids_array.shape[1]], dtype=np.int64)
        scales = np.array(
            [noise_scale, length_scale, noise_w_scale],
            dtype=np.float32,
        )

        args = {
            "input": phoneme_ids_array,
            "input_lengths": phoneme_ids_lengths,
            "scales": scales,
        }

        if self.config.num_speakers <= 1:
            speaker_id = None

        if (self.config.num_speakers > 1) and (speaker_id is None):
            # Default speaker
            speaker_id = self.config.default_speaker_id

        if speaker_id is not None:
            sid = np.array([speaker_id], dtype=np.int64)
            args["sid"] = sid

        # Synthesize through onnx
        if self._run_options is None:
            result = self.session.run(None, args)
        else:
            result = self.session.run(None, args, self._run_options)
        audio = result[0].squeeze()
        if not include_alignments:
            return audio

        if len(result) == 1:
            # Alignment is not available from voice model
            return audio, None

        # Number of samples for each phoneme id
        phoneme_id_samples = (result[1].squeeze() * self.config.hop_length).astype(
            np.int64
        )

        return audio, phoneme_id_samples
