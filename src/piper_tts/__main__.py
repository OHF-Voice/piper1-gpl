"""Piper main script."""

import argparse
import logging
import shutil
import sys
import tempfile
import time
import wave
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pathvalidate import sanitize_filename

from . import AudioChunk, PiperVoice, SynthesisConfig
from .audio_playback import AudioPlayer
from .voice import _with_sentence_silence

_FILE = Path(__file__)
_LOGGER = logging.getLogger(_FILE.stem)


def _get_version() -> str:
    """Get the version of the installed piper-tts package."""
    try:
        return version("piper-tts")
    except PackageNotFoundError:
        return "unknown"


def main() -> None:
    """Run piper text-to-speech engine."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-V", "--version", action="version", version=f"piper {_get_version()}"
    )
    parser.add_argument("-m", "--model", required=True, help="Path to Onnx model file")
    parser.add_argument("-c", "--config", help="Path to model config file")
    parser.add_argument(
        "-i",
        "--input-file",
        "--input_file",
        action="append",
        help="Paths to input text files",
    )
    parser.add_argument(
        "-f",
        "--output-file",
        "--output_file",
        help=(
            "Path to output WAV file, or - to write WAV to stdout. "
            "With no output option, play audio with ffplay if available "
            "or write output.wav."
        ),
    )
    parser.add_argument(
        "-d",
        "--output-dir",
        "--output_dir",
        help="Write one WAV file per input line to this directory",
    )
    parser.add_argument(
        "--output-dir-naming",
        choices=("timestamp", "text"),
        default="timestamp",
        help="Naming scheme for WAV files in output directory (default: timestamp)",
    )
    parser.add_argument(
        "--output-raw",
        "--output_raw",
        action="store_true",
        help="Stream raw audio to stdout",
    )
    #
    parser.add_argument("-s", "--speaker", type=int, help="Id of speaker (default: 0)")
    parser.add_argument(
        "--length-scale", "--length_scale", type=float, help="Phoneme length"
    )
    parser.add_argument(
        "--noise-scale", "--noise_scale", type=float, help="Generator noise"
    )
    parser.add_argument(
        "--noise-w-scale",
        "--noise_w_scale",
        "--noise-w",
        "--noise_w",
        type=float,
        help="Phoneme width noise",
    )
    #
    parser.add_argument("--cuda", action="store_true", help="Use GPU")
    parser.add_argument(
        "--intra-op-threads",
        type=int,
        default=0,
        help="CPU threads per ONNX Runtime operator (0 lets the runtime choose)",
    )
    #
    parser.add_argument(
        "--sentence-silence",
        "--sentence_silence",
        type=float,
        default=0.0,
        help="Seconds of silence after each sentence",
    )
    parser.add_argument(
        "--volume", type=float, default=1.0, help="Volume multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--no-normalize", action="store_true", help="Don't normalize audio"
    )
    #
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        action="append",
        help=(
            "Data directory to check for voice models; may be repeated "
            "(default: current directory)"
        ),
    )
    parser.add_argument(
        "--extra-models-dir",
        "--extra_models_dir",
        help=(
            "Directory for extra models that voices download, like the Chinese "
            "g2pW model (default: current directory)"
        ),
    )
    #
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to console"
    )
    args, unknown_args = parser.parse_known_args()
    if args.intra_op_threads < 0:
        parser.error("--intra-op-threads must be non-negative")
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    if not args.data_dir:
        # Not a default of the argument: "append" would add to it, so the
        # current directory would always come first.
        args.data_dir = [str(Path.cwd())]

    _LOGGER.debug(args)

    if args.input_file:
        # Input text from file(s)
        def lines() -> Iterable[str]:
            for input_path in args.input_file:
                _LOGGER.debug("Reading text from %s", input_path)
                with open(input_path, "r", encoding="utf-8") as input_file:
                    for line in input_file:
                        line = line.strip()
                        if line:
                            yield line

    else:
        # Input text from args or stdin
        texts: Iterable[str]
        if unknown_args:
            # parse_known_args leaves the option separator in the text.
            if unknown_args[0] == "--":
                unknown_args = unknown_args[1:]
            texts = [" ".join(unknown_args)]
        else:
            texts = sys.stdin

        def lines() -> Iterable[str]:
            for line in texts:
                line = line.strip()
                if line:
                    yield line

    model_path = Path(args.model)
    if not model_path.is_file():
        # Look in data directories
        voice_name = args.model
        for data_dir in args.data_dir:
            maybe_model_path = Path(data_dir) / f"{voice_name}.onnx"
            _LOGGER.debug("Checking '%s'", maybe_model_path)
            if maybe_model_path.is_file():
                model_path = maybe_model_path
                break

    if not model_path.is_file():
        raise ValueError(
            f"Unable to find voice: {model_path} (use piper_tts.download_voices)"
        )

    # Load voice
    _LOGGER.debug("Loading voice: '%s'", model_path)
    voice = PiperVoice.load(
        model_path,
        config_path=args.config,
        use_cuda=args.cuda,
        download_dir=args.extra_models_dir,
        intra_op_num_threads=args.intra_op_threads,
    )
    syn_config = SynthesisConfig(
        speaker_id=args.speaker,
        length_scale=args.length_scale,
        noise_scale=args.noise_scale,
        noise_w_scale=args.noise_w_scale,
        normalize_audio=(not args.no_normalize),
        volume=args.volume,
        sentence_silence=args.sentence_silence,
    )

    wav_file: wave.Wave_write

    def open_output_wav(path: Path) -> "wave.Wave_write":
        # Input files are read lazily, so opening one for writing loses its text.
        if args.input_file and path.exists():
            for input_path in args.input_file:
                if path.samefile(input_path):
                    parser.error(f"Refusing to overwrite input file: {input_path}")

        return wave.open(str(path), "wb")

    def audio_chunks() -> Iterable[AudioChunk]:
        # Sentences of every line, so that silence also goes between lines
        sentence_chunks = (
            audio_chunk
            for line in lines()
            for audio_chunk in voice.synthesize(line, syn_config)
        )
        return _with_sentence_silence(sentence_chunks, syn_config)

    def lines_to_wav() -> None:
        # Set up front so that input without speech still gives a valid WAV file
        wav_file.setframerate(voice.config.sample_rate)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        for audio_chunk in audio_chunks():
            wav_file.writeframes(audio_chunk.audio_int16_bytes)

    if args.output_raw:
        # Write raw audio to stdout as its produced
        for audio_chunk in audio_chunks():
            sys.stdout.buffer.write(audio_chunk.audio_int16_bytes)
            sys.stdout.buffer.flush()
    elif args.output_dir:
        # Write multiple WAV files to a directory, one per line
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        last_timestamp = 0

        for line in lines():
            if args.output_dir_naming == "text":
                # WAV file is named after input text (may overwrite).
                # Leave room for .wav in the 255 byte limit of file names.
                text = sanitize_filename(line.strip(), max_len=255 - len(".wav"))
                wav_path = output_dir / f"{text}.wav"
            else:
                # WAV file is named with a unique timestamp. The clock can
                # return the same value for two lines (on Windows it ticks
                # every ~16 ms), so never reuse or go below the last one.
                last_timestamp = max(time.monotonic_ns(), last_timestamp + 1)
                wav_path = output_dir / f"{last_timestamp}.wav"

            wav_file = open_output_wav(wav_path)
            with wav_file:
                voice.synthesize_wav(line, wav_file, syn_config)

            _LOGGER.info("Wrote %s", wav_path)
    else:
        if args.output_file == "-":
            # Write WAV file to stdout
            with tempfile.NamedTemporaryFile("wb+", suffix=".wav") as temp_wav_file:
                wav_file = wave.open(temp_wav_file, "wb")
                with wav_file:
                    lines_to_wav()

                temp_wav_file.seek(0)
                shutil.copyfileobj(temp_wav_file, sys.stdout.buffer)
        elif (not args.output_file) and AudioPlayer.is_available():
            # Play audio using ffplay
            with AudioPlayer(voice.config.sample_rate) as player:
                for audio_chunk in audio_chunks():
                    player.play(audio_chunk.audio_int16_bytes)
        else:
            # Write to WAV file
            if not args.output_file:
                _LOGGER.warning(
                    "Audio playback is not available (ffplay). Writing audio to output.wav."
                )
                args.output_file = "output.wav"

            wav_file = open_output_wav(Path(args.output_file))
            with wav_file:
                lines_to_wav()


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
