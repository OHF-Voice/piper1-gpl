"""PyTorch Lightning dataset."""

import csv
import gc
import itertools
import json
import logging
import math
import os
import shutil
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import librosa
import lightning as L
import numpy as np
import torch
from pysilero_vad import SileroVoiceActivityDetector
from torch import FloatTensor, LongTensor
from torch.utils.data import DataLoader, Dataset, Sampler, random_split

from piper_tts.config import PhonemeType, PiperConfig
from piper_tts.phoneme_ids import DEFAULT_PHONEME_ID_MAP
from piper_tts.phoneme_ids import phonemes_to_ids as default_phonemes_to_ids
from piper_tts.phonemize_espeak import EspeakPhonemizer

from ..phoneme_counts import SIDECAR_NAME as PHONEME_COUNTS_SIDECAR_NAME
from ..phoneme_counts import count_cached_phonemes
from .mel_processing import spectrogram_torch
from .utils import get_cache_id

_LOGGER = logging.getLogger(__name__)
VAD_SAMPLE_RATE = 16000


@contextmanager
def _complete_file(path: Path) -> Iterator[Path]:
    """Yield a temporary path to write, and move it to path once it is complete.

    prepare_data never rewrites an existing cache file, so one that was cut off
    by an interrupted write would be used as is from then on.
    """
    # Not a TemporaryDirectory: on Windows, files moved out of one stay private to
    # the user, and a cache may be shared.
    temp_dir = path.parent / f".tmp-{uuid.uuid4().hex[:8]}"
    temp_dir.mkdir()
    try:
        temp_path = temp_dir / path.name
        yield temp_path
        temp_path.replace(path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@dataclass
class CachedUtterance:
    phoneme_ids_path: Path
    audio_norm_path: Path
    audio_spec_path: Path
    text: Optional[str] = None
    speaker_id: Optional[int] = None


class DatasetType(str, Enum):
    TEXT = "text"
    PHONEME_IDS = "phoneme_ids"


class VitsDataModule(L.LightningDataModule):
    def __init__(
        self,
        csv_path: Union[str, Path],
        cache_dir: Union[str, Path],
        espeak_voice: str,
        config_path: Union[str, Path],
        voice_name: str,
        sample_rate: int = 22050,
        audio_dir: Optional[Union[str, Path]] = None,
        alignments_dir: Optional[Union[str, Path]] = None,
        num_symbols: int = 256,
        num_speakers: int = 1,
        batch_size: int = 32,
        validation_split: float = 0.1,
        num_test_examples: int = 5,
        filter_length: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        segment_size: int = 8192,
        num_workers: int = 1,
        trim_silence: bool = True,
        keep_seconds_before_silence: float = 0.25,
        keep_seconds_after_silence: float = 0.25,
        phoneme_type: Optional[str] = None,
        dataset_type: Union[str, DatasetType] = DatasetType.TEXT.value,
        phonemes_path: Optional[Union[str, Path]] = None,
        vowel_clusters: Optional[str] = None,
        # Group similar-length utterances into the same batch, so the collate
        # pads much less. See LengthBucketSampler. Off by default: it changes
        # batch composition, so turning it on mid-run changes the training
        # distribution of a schedule already in progress. Worth enabling for a
        # new run, especially on a corpus with a long duration tail.
        length_bucketing: bool = False,
        bucket_multiplier: int = 32,
    ) -> None:
        super().__init__()

        self.csv_path = Path(csv_path)
        self.cache_dir = Path(cache_dir)
        self.espeak_voice = espeak_voice
        self.config_path = Path(config_path)
        self.voice_name = voice_name

        self.sample_rate = sample_rate
        self.num_symbols = num_symbols
        self.num_speakers = num_speakers

        if audio_dir is not None:
            self.audio_dir = Path(audio_dir)
        else:
            self.audio_dir = self.csv_path.parent

        if alignments_dir is not None:
            self.alignments_dir = Path(alignments_dir)
        else:
            self.alignments_dir = self.csv_path.parent / "alignments"

        self.batch_size = batch_size
        self.validation_split = validation_split
        self.num_test_examples = num_test_examples

        # Mel
        self.filter_length = filter_length
        self.hop_length = hop_length
        self.win_length = win_length

        self.segment_size = segment_size
        self.num_workers = num_workers
        self.length_bucketing = length_bucketing
        self.bucket_multiplier = bucket_multiplier

        # Silence trimming
        self.trim_silence = trim_silence
        self.keep_seconds_before_silence = keep_seconds_before_silence
        self.keep_seconds_after_silence = keep_seconds_after_silence

        self.piper_config: Optional[PiperConfig] = None
        self.is_multispeaker = self.num_speakers > 1

        # Phonemes
        if phoneme_type is None:
            self.phoneme_type = PhonemeType.ESPEAK
        else:
            self.phoneme_type = PhonemeType(phoneme_type)

        if isinstance(dataset_type, DatasetType):
            self.dataset_type = dataset_type
        else:
            self.dataset_type = DatasetType(dataset_type)

        self.phonemes_path: Optional[Path] = None
        if phonemes_path is not None:
            self.phonemes_path = Path(phonemes_path)

        # Vowel clusters to merge into single phonemes (diphthongs).
        # Expecting [["<vowel>", "<vowel>"], ...]
        self.vowel_clusters: Optional[Set[Tuple[str, ...]]] = None
        if vowel_clusters:
            self.vowel_clusters = {tuple(vc) for vc in json.loads(vowel_clusters)}

    def prepare_data(self):
        self._prepare_data()
        # A phonemizer holding an onnxruntime session (g2pW for pinyin) can outlive
        # _prepare_data as cyclic garbage. If the GC first reaches it inside a forked
        # DataLoader worker, the session's destructor blocks on thread-pool state
        # copied from this process and training hangs at a random epoch. Collect it
        # here, before the workers fork.
        gc.collect()

    def _prepare_data(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        phoneme_id_map = DEFAULT_PHONEME_ID_MAP
        phonemes_to_ids = default_phonemes_to_ids

        if self.phonemes_path:
            _LOGGER.debug("Loading phoneme map from %s", self.phonemes_path)
            with open(self.phonemes_path, "r", encoding="utf-8") as phonemes_file:
                phoneme_id_map = json.load(phonemes_file)

            # Ensure ids are lists
            max_phoneme_id = 0
            for phoneme, phoneme_ids in list(phoneme_id_map.items()):
                if not isinstance(phoneme_ids, list):
                    phoneme_ids = [phoneme_ids]
                    phoneme_id_map[phoneme] = phoneme_ids

                max_phoneme_id = max(max_phoneme_id, max(phoneme_ids))
        elif self.phoneme_type == PhonemeType.PINYIN:
            from piper_tts.phonemize_chinese import PHONEME_TO_ID
            from piper_tts.phonemize_chinese import (
                phonemes_to_ids as chinese_phonemes_to_ids,
            )

            phoneme_id_map = PHONEME_TO_ID
            phonemes_to_ids = chinese_phonemes_to_ids

        self.piper_config = PiperConfig(
            num_symbols=self.num_symbols,
            num_speakers=self.num_speakers,
            sample_rate=self.sample_rate,
            espeak_voice=self.espeak_voice,
            phoneme_id_map=phoneme_id_map,
            phoneme_type=self.phoneme_type,
            piper_version="1.5.0",
            hop_length=self.hop_length,
            vowel_clusters=self.vowel_clusters,
        )

        if self.vowel_clusters:
            _LOGGER.info(
                "Vowel clusters will be merged. This voice will only work with Piper 1.5 or higher."
            )

        speaker_id_map: Dict[str, int] = {}
        if self.is_multispeaker:
            # Generate speaker id map
            with open(self.csv_path, "r", encoding="utf-8-sig") as csv_file:
                reader = csv.reader(csv_file, delimiter="|")
                for row in reader:
                    assert (
                        len(row) >= 3
                    ), "Expected CSV columns for multi-speaker metadata: wav|speaker|text"
                    speaker_name = row[1]
                    if speaker_name in speaker_id_map:
                        continue

                    speaker_id_map[speaker_name] = len(speaker_id_map)

            assert (
                len(speaker_id_map) <= self.num_speakers
            ), "More speakers in metadata than num_speakers"

            if len(speaker_id_map) != self.num_speakers:
                _LOGGER.warning(
                    "Expected %s speakers in the dataset, got %s",
                    self.num_speakers,
                    len(speaker_id_map),
                )

            self.piper_config.speaker_id_map = speaker_id_map

        # Write config now so it exists even if preprocessing stops partway;
        # it's written again with phoneme counts at the end.
        self._write_config()

        if self.phoneme_type == PhonemeType.PINYIN:
            from piper_tts.phonemize_chinese import ChinesePhonemizer

            # g2pW -> pinyin -> phonemes
            phonemizer = ChinesePhonemizer(model_dir=Path.cwd() / "local" / "g2pW")

            def phonemize(text: str) -> list[list[str]]:
                return phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.HEBREW:
            from piper_tts.phonemize_hebrew import HebrewPhonemizer

            # Nakdimon (niqqud) -> IPA G2P (default IPA id map)
            hebrew_phonemizer = HebrewPhonemizer()

            def phonemize(text: str) -> list[list[str]]:
                return hebrew_phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.JAPANESE:
            from piper_tts.phonemize_japanese import JapanesePhonemizer

            # OpenJTalk -> IPA + pitch accent (default IPA id map)
            japanese_phonemizer = JapanesePhonemizer()

            def phonemize(text: str) -> list[list[str]]:
                return japanese_phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.THAI:
            from piper_tts.phonemize_thai import ThaiPhonemizer

            # TLTK segmentation + G2P -> IPA + tone digits (default IPA id map)
            thai_phonemizer = ThaiPhonemizer()

            def phonemize(text: str) -> list[list[str]]:
                return thai_phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.LITHUANIAN:
            from piper_tts.phonemize_lithuanian import LithuanianPhonemizer

            # espeak-ng IPA + pitch accent dictionary (default IPA id map plus
            # one symbol); the dictionary ships with piper as package data.
            lithuanian_phonemizer = LithuanianPhonemizer()

            def phonemize(text: str) -> list[list[str]]:
                return lithuanian_phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.RULES:
            from piper_tts.phonemize_rules import RulesPhonemizer

            # Grapheme rule table shipped with piper; espeak_voice names the
            # language (xh, st, tn). Output is inside the default IPA id map.
            rules_phonemizer = RulesPhonemizer(self.espeak_voice)

            def phonemize(text: str) -> list[list[str]]:
                return rules_phonemizer.phonemize(text)

        elif self.phoneme_type == PhonemeType.TEXT:
            # text = phonemes

            def phonemize(text: str) -> list[list[str]]:
                return [list(unicodedata.normalize("NFD", text))]

        else:
            if self.phoneme_type != PhonemeType.ESPEAK:
                raise ValueError(f"Unexpected phoneme type: {self.phoneme_type}")

            # espeak-ng
            phonemizer = EspeakPhonemizer()

            def phonemize(text: str) -> list[list[str]]:
                return phonemizer.phonemize(
                    self.espeak_voice, text, vowel_clusters=self.vowel_clusters
                )

        vad = SileroVoiceActivityDetector()

        num_utterances = 0
        phoneme_ids_paths: List[Path] = []
        report_prepare: Optional[bool] = None
        with open(self.csv_path, "r", encoding="utf-8-sig") as csv_file:
            reader = csv.reader(csv_file, delimiter="|")
            for row_number, row in enumerate(reader, start=1):
                utt_id = row[0]
                speaker_id: Optional[int] = None
                if self.is_multispeaker:
                    assert (
                        len(row) >= 3
                    ), "Expected CSV columns for multi-speaker metadata: wav|speaker|text"
                    speaker_name = row[1]
                    speaker_id = speaker_id_map[speaker_name]

                audio_path = self.audio_dir / utt_id
                if not audio_path.exists():
                    audio_path = self.audio_dir / f"{utt_id}.wav"

                if not audio_path.exists():
                    _LOGGER.warning("Missing audio file: %s", audio_path)
                    continue

                if self.dataset_type == DatasetType.PHONEME_IDS:
                    # utt_id|text|phoneme_ids
                    # or
                    # utt_id|speaker_id|text|phoneme_ids
                    text = row[-2]
                else:
                    # utt_id|text
                    # or
                    # utt_id|speaker_id|text
                    text = row[-1]

                cache_id = get_cache_id(row_number, text, speaker_id=speaker_id)

                # text
                text_path = self.cache_dir / f"{cache_id}.txt"
                if not text_path.exists():
                    with _complete_file(text_path) as temp_path:
                        temp_path.write_text(text, encoding="utf-8")

                if self.dataset_type == DatasetType.PHONEME_IDS:
                    phoneme_ids_str = row[-1]

                    # ids separated by whitespace
                    phoneme_ids = [int(p_id) for p_id in phoneme_ids_str.split()]
                    max_phoneme_id = max(phoneme_ids)
                    assert (
                        self.num_symbols > max_phoneme_id
                    ), f"Number of symbols ({self.num_symbols}) must be greater than max phoneme id ({max_phoneme_id})"

                    # phoneme ids
                    phoneme_ids_path = self.cache_dir / f"{cache_id}.phonemes.pt"
                    if not phoneme_ids_path.exists():
                        with _complete_file(phoneme_ids_path) as temp_path:
                            torch.save(torch.LongTensor(phoneme_ids), temp_path)
                        if report_prepare is None:
                            report_prepare = True
                else:
                    # phonemes
                    phonemes: Optional[List[List[str]]] = None
                    phonemes_path = self.cache_dir / f"{cache_id}.phonemes.txt"
                    if not phonemes_path.exists():
                        phonemes = phonemize(text)
                        with _complete_file(phonemes_path) as temp_path:
                            with open(
                                temp_path, "w", encoding="utf-8"
                            ) as phonemes_file:
                                for sentence_phonemes in phonemes:
                                    print(
                                        "".join(sentence_phonemes), file=phonemes_file
                                    )

                        if report_prepare is None:
                            report_prepare = True

                    # phoneme ids
                    phoneme_ids_path = self.cache_dir / f"{cache_id}.phonemes.pt"
                    if not phoneme_ids_path.exists():
                        if phonemes is None:
                            phonemes = phonemize(text)

                        phoneme_ids = list(
                            itertools.chain(
                                *(
                                    phonemes_to_ids(
                                        sentence_phonemes, id_map=phoneme_id_map
                                    )
                                    for sentence_phonemes in phonemes
                                )
                            )
                        )
                        with _complete_file(phoneme_ids_path) as temp_path:
                            torch.save(torch.LongTensor(phoneme_ids), temp_path)
                        if report_prepare is None:
                            report_prepare = True

                # normalized audio
                norm_audio_path = self.cache_dir / f"{cache_id}.audio.pt"
                audio_norm_tensor: Optional[torch.Tensor] = None
                if not norm_audio_path.exists():
                    audio_norm_array, audio_sample_rate = librosa.load(
                        path=audio_path, sr=self.sample_rate, mono=True
                    )
                    if self.trim_silence:
                        if audio_sample_rate != VAD_SAMPLE_RATE:
                            # VAD needs 16Khz
                            audio_16khz_array, _sr = librosa.load(
                                path=audio_path, sr=VAD_SAMPLE_RATE, mono=True
                            )
                        else:
                            audio_16khz_array = audio_norm_array

                        audio_norm_array = self._trim_silence(
                            audio_norm_array, audio_16khz_array, vad
                        )

                    audio_norm_tensor = torch.FloatTensor(audio_norm_array)
                    with _complete_file(norm_audio_path) as temp_path:
                        torch.save(audio_norm_tensor, temp_path)
                    if report_prepare is None:
                        report_prepare = True

                # mel spectrogram
                audio_spec_path = self.cache_dir / f"{cache_id}.spec.pt"
                if not audio_spec_path.exists():
                    if audio_norm_tensor is None:
                        # Load audio from cache
                        audio_norm_tensor = torch.load(norm_audio_path)

                    assert audio_norm_tensor is not None

                    audio_spec_tensor = spectrogram_torch(
                        y=audio_norm_tensor.unsqueeze(0),
                        n_fft=self.filter_length,
                        sampling_rate=self.sample_rate,
                        hop_size=self.hop_length,
                        win_size=self.win_length,
                        center=False,
                    ).squeeze(0)
                    with _complete_file(audio_spec_path) as temp_path:
                        torch.save(audio_spec_tensor, temp_path)
                    if report_prepare is None:
                        report_prepare = True

                num_utterances += 1
                phoneme_ids_paths.append(phoneme_ids_path)
                if report_prepare:
                    _LOGGER.info("Processing utterances...")
                    report_prepare = False

        _LOGGER.info("Processed %s utterance(s)", num_utterances)

        try:
            self.piper_config.phoneme_counts = count_cached_phonemes(
                phoneme_ids_paths,
                phoneme_id_map,
                sidecar_path=self.cache_dir / PHONEME_COUNTS_SIDECAR_NAME,
            )
        except ValueError as err:
            # A phoneme with several ids can't be counted; never stop
            # training over it.
            _LOGGER.warning("Not writing phoneme counts: %s", err)
        else:
            _LOGGER.info(
                "Training data uses %s of %s phoneme(s) in the id map",
                len(self.piper_config.phoneme_counts),
                len(phoneme_id_map),
            )
            self._write_config()

    def _write_config(self) -> None:
        assert self.piper_config is not None
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as config_file:
            json.dump(
                self.piper_config.to_dict(),
                config_file,
                ensure_ascii=False,
                indent=2,
            )

    def setup(self, stage: str) -> None:
        assert self.piper_config is not None

        all_utts: list[CachedUtterance] = []
        speaker_id_map = self.piper_config.speaker_id_map

        with open(self.csv_path, "r", encoding="utf-8-sig") as csv_file:
            reader = csv.reader(csv_file, delimiter="|")
            for row_number, row in enumerate(reader, start=1):
                utt_id = row[0]
                speaker_id: Optional[int] = None
                if self.is_multispeaker:
                    assert (
                        len(row) >= 3
                    ), "Expected CSV columns for multi-speaker metadata: wav|speaker|text"
                    speaker_name = row[1]
                    speaker_id = speaker_id_map[speaker_name]

                audio_path = self.audio_dir / utt_id
                if not audio_path.exists():
                    audio_path = self.audio_dir / f"{utt_id}.wav"

                if not audio_path.exists():
                    _LOGGER.warning("Missing audio file: %s", audio_path)
                    continue

                if self.dataset_type == DatasetType.PHONEME_IDS:
                    # utt_id|text|phoneme_ids or utt_id|speaker_id|text|phoneme_ids
                    text = row[-2]
                else:
                    # utt_id|text or utt_id|speaker_id|text
                    text = row[-1]

                cache_id = get_cache_id(row_number, text, speaker_id=speaker_id)

                phoneme_ids_path = self.cache_dir / f"{cache_id}.phonemes.pt"
                if not phoneme_ids_path.exists():
                    _LOGGER.warning(
                        "Missing phoneme ids for %s: %s",
                        audio_path,
                        phoneme_ids_path,
                    )
                    continue

                audio_norm_path = self.cache_dir / f"{cache_id}.audio.pt"
                if not audio_norm_path.exists():
                    _LOGGER.warning(
                        "Missing normalized audio for %s: %s",
                        audio_path,
                        audio_norm_path,
                    )
                    continue

                audio_spec_path = self.cache_dir / f"{cache_id}.spec.pt"
                if not audio_spec_path.exists():
                    _LOGGER.warning(
                        "Missing mel spec for %s: %s",
                        audio_path,
                        audio_spec_path,
                    )
                    continue

                text: Optional[str] = None
                text_path = self.cache_dir / f"{cache_id}.txt"
                if text_path.exists():
                    text = text_path.read_text(encoding="utf-8")

                all_utts.append(
                    CachedUtterance(
                        phoneme_ids_path=phoneme_ids_path,
                        audio_norm_path=audio_norm_path,
                        audio_spec_path=audio_spec_path,
                        text=text,
                        speaker_id=speaker_id,
                    )
                )

        if not all_utts:
            raise ValueError(
                f"No usable utterances in {self.csv_path} "
                "(see the warnings above for missing audio or cache files)"
            )

        full_dataset = VitsDataset(all_utts)

        n = len(full_dataset)
        valid_set_size = int(n * self.validation_split)
        num_test = min(self.num_test_examples, max(0, n - valid_set_size - 1))
        train_set_size = n - valid_set_size - num_test
        self.train_dataset, self.test_dataset, self.val_dataset = random_split(
            full_dataset, [train_set_size, num_test, valid_set_size]
        )

    def _make_dataloader(
        self,
        dataset,
        shuffle: bool = False,
        drop_last: bool = False,
        batch_sampler: Optional[Sampler] = None,
    ) -> DataLoader:
        kwargs = dict(
            collate_fn=UtteranceCollate(
                is_multispeaker=(self.num_speakers > 1), segment_size=self.segment_size
            ),
            num_workers=self.num_workers,
            pin_memory=True,
        )
        if batch_sampler is not None:
            # batch_sampler owns batching entirely; DataLoader rejects
            # batch_size/shuffle/drop_last alongside it.
            kwargs["batch_sampler"] = batch_sampler
        else:
            kwargs["batch_size"] = self.batch_size
            kwargs["shuffle"] = shuffle
            kwargs["drop_last"] = drop_last
        # persistent_workers/prefetch_factor are only valid with workers
        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 4
        return DataLoader(dataset, **kwargs)

    def train_dataloader(self):
        # shuffle=True: main never shuffles, so batch order is identical every
        # epoch. drop_last avoids a tiny ragged final batch.
        drop_last = len(self.train_dataset) > self.batch_size
        if not drop_last:
            _LOGGER.warning(
                "Train split (%s) is not larger than batch_size (%s) ",
                len(self.train_dataset),
                self.batch_size,
            )
        if self.length_bucketing:
            # random_split hands back a Subset, so map the subset positions
            # back onto the CachedUtterance records the sampler measures.
            utterances = [
                self.train_dataset.dataset.utts[i] for i in self.train_dataset.indices
            ]
            _LOGGER.info(
                "Length bucketing enabled (window %s batches)",
                self.bucket_multiplier,
            )
            return self._make_dataloader(
                self.train_dataset,
                batch_sampler=LengthBucketSampler(
                    utterances,
                    batch_size=self.batch_size,
                    drop_last=drop_last,
                    bucket_multiplier=self.bucket_multiplier,
                ),
            )

        return self._make_dataloader(
            self.train_dataset, shuffle=True, drop_last=drop_last
        )

    def test_dataloader(self):
        return self._make_dataloader(self.test_dataset)

    def val_dataloader(self):
        return self._make_dataloader(self.val_dataset)

    def _trim_silence(
        self,
        audio_original_array: np.ndarray,
        audio_16khz_array: np.ndarray,
        vad: SileroVoiceActivityDetector,
        threshold: float = 0.2,
    ) -> np.ndarray:
        """Trims silence from original array."""
        vad.reset()

        first_chunk: Optional[int] = None
        last_chunk: Optional[int] = None
        first_sample: Optional[int] = None
        last_sample: Optional[int] = None

        samples_per_chunk = vad.chunk_samples()
        seconds_per_chunk: float = samples_per_chunk / VAD_SAMPLE_RATE
        num_chunks = len(audio_16khz_array) // samples_per_chunk

        # Determine main block of speech
        for chunk_idx in range(num_chunks):
            chunk_offset = chunk_idx * samples_per_chunk
            chunk = audio_16khz_array[chunk_offset : chunk_offset + samples_per_chunk]
            if len(chunk) < samples_per_chunk:
                # Can't process
                continue

            prob = vad.process_array(chunk)
            is_speech = prob >= threshold

            if is_speech:
                if first_chunk is None:
                    # First speech chunk
                    first_chunk = chunk_idx

                # Last speech chunk so far. Set on every speech chunk so that
                # utterances with a single speech chunk (e.g. short phrases like
                # "yes") are still trimmed instead of being skipped entirely.
                last_chunk = chunk_idx

        if (first_chunk is not None) and (last_chunk is not None):
            # Expand with seconds before/after silence
            num_original_samples = len(audio_original_array)
            audio_seconds = len(audio_16khz_array) / 16000

            first_sec = first_chunk * seconds_per_chunk
            first_sec = max(0, first_sec - self.keep_seconds_before_silence)
            first_sample = int(
                math.floor(num_original_samples * (first_sec / audio_seconds))
            )

            last_sec = (last_chunk + 1) * seconds_per_chunk
            last_sec = min(audio_seconds, last_sec + self.keep_seconds_after_silence)
            last_sample = int(
                math.ceil(num_original_samples * (last_sec / audio_seconds))
            )

        return audio_original_array[first_sample:last_sample]


@dataclass
class UtteranceTensors:
    phoneme_ids: LongTensor
    spectrogram: FloatTensor
    audio_norm: FloatTensor
    speaker_id: Optional[LongTensor] = None
    text: Optional[str] = None

    @property
    def spec_length(self) -> int:
        return self.spectrogram.size(1)


@dataclass
class Batch:
    phoneme_ids: LongTensor
    phoneme_lengths: LongTensor
    spectrograms: FloatTensor
    spectrogram_lengths: LongTensor
    audios: FloatTensor
    audio_lengths: LongTensor
    speaker_ids: Optional[LongTensor] = None


class LengthBucketSampler(Sampler[List[int]]):
    """Batch sampler that groups utterances of similar length together.

    UtteranceCollate pads every batch to its longest member, and nothing else
    orders the data, so a uniformly shuffled batch is padded to roughly the
    longest utterance in the corpus. On a corpus whose p90 is 11 s but whose
    tail reaches 20 s, almost every batch drags in something near the tail and
    the padding dominates.

    Each epoch the indices are shuffled, cut into windows of
    `batch_size * bucket_multiplier`, and sorted by length inside the window
    before being split into batches. Batch order is then shuffled again. That
    keeps the sampling stochastic while making individual batches
    length-homogeneous.

    Lengths come from the size of the cached audio tensor on disk. It is a
    plain 1-D float32 tensor, so its byte size is proportional to its sample
    count, and os.stat costs nothing next to loading every tensor up front.
    """

    def __init__(
        self,
        utterances: Sequence["CachedUtterance"],
        batch_size: int,
        drop_last: bool = True,
        bucket_multiplier: int = 32,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.window = max(batch_size, batch_size * bucket_multiplier)
        self.generator = generator

        self.lengths: List[int] = []
        for utt in utterances:
            try:
                self.lengths.append(os.path.getsize(utt.audio_norm_path))
            except OSError:
                # Sorts with the shortest; a missing file fails later anyway.
                self.lengths.append(0)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        order = torch.randperm(len(self.lengths), generator=self.generator).tolist()

        batches: List[List[int]] = []
        for start in range(0, len(order), self.window):
            window = sorted(
                order[start : start + self.window], key=lambda i: self.lengths[i]
            )
            for offset in range(0, len(window), self.batch_size):
                batch = window[offset : offset + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        for index in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[index]


class VitsDataset(Dataset):
    def __init__(self, utts: list[CachedUtterance]):
        self.utts = utts

    def __len__(self):
        return len(self.utts)

    def __getitem__(self, idx) -> UtteranceTensors:
        utt = self.utts[idx]
        return UtteranceTensors(
            phoneme_ids=torch.load(utt.phoneme_ids_path),
            audio_norm=torch.load(utt.audio_norm_path),
            spectrogram=torch.load(utt.audio_spec_path),
            speaker_id=(
                LongTensor([utt.speaker_id]) if utt.speaker_id is not None else None
            ),
            text=utt.text,
        )


class UtteranceCollate:
    def __init__(self, is_multispeaker: bool, segment_size: int):
        self.is_multispeaker = is_multispeaker
        self.segment_size = segment_size

    def __call__(self, utterances: Sequence[UtteranceTensors]) -> Batch:
        num_utterances = len(utterances)
        assert num_utterances > 0, "No utterances"

        max_phonemes_length = 0
        max_spec_length = 0
        max_audio_length = 0

        num_mels = 0

        # Determine lengths
        for utt_idx, utt in enumerate(utterances):
            assert utt.spectrogram is not None
            assert utt.audio_norm is not None

            phoneme_length = utt.phoneme_ids.size(0)
            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(0)

            max_phonemes_length = max(max_phonemes_length, phoneme_length)
            max_spec_length = max(max_spec_length, spec_length)
            max_audio_length = max(max_audio_length, audio_length)

            num_mels = utt.spectrogram.size(0)
            if self.is_multispeaker:
                assert utt.speaker_id is not None, "Missing speaker id"

        # Audio cannot be smaller than segment size (8192)
        max_audio_length = max(max_audio_length, self.segment_size)

        # Create padded tensors
        phonemes_padded = LongTensor(num_utterances, max_phonemes_length)
        spec_padded = FloatTensor(num_utterances, num_mels, max_spec_length)
        audio_padded = FloatTensor(num_utterances, 1, max_audio_length)

        phonemes_padded.zero_()
        spec_padded.zero_()
        audio_padded.zero_()

        phoneme_lengths = LongTensor(num_utterances)
        spec_lengths = LongTensor(num_utterances)
        audio_lengths = LongTensor(num_utterances)

        speaker_ids: Optional[LongTensor] = None
        if self.is_multispeaker:
            speaker_ids = LongTensor(num_utterances)

        # Sort by decreasing spectrogram length
        sorted_utterances = sorted(
            utterances, key=lambda u: u.spectrogram.size(1), reverse=True
        )
        for utt_idx, utt in enumerate(sorted_utterances):
            phoneme_length = utt.phoneme_ids.size(0)

            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(0)

            phonemes_padded[utt_idx, :phoneme_length] = utt.phoneme_ids
            phoneme_lengths[utt_idx] = phoneme_length

            spec_padded[utt_idx, :, :spec_length] = utt.spectrogram
            spec_lengths[utt_idx] = spec_length

            audio_padded[utt_idx, :, :audio_length] = utt.audio_norm
            audio_lengths[utt_idx] = audio_length

            if utt.speaker_id is not None:
                assert speaker_ids is not None
                speaker_ids[utt_idx] = utt.speaker_id

        return Batch(
            phoneme_ids=phonemes_padded,
            phoneme_lengths=phoneme_lengths,
            spectrograms=spec_padded,
            spectrogram_lengths=spec_lengths,
            audios=audio_padded,
            audio_lengths=audio_lengths,
            speaker_ids=speaker_ids,
        )
