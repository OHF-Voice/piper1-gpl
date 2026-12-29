"""Flask web server with HTTP API for Piper."""

import argparse
import io
import json
import logging
import math
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlopen

from flask import Flask, Response, abort, render_template, request

from . import PiperVoice, SynthesisConfig
from .download_voices import VOICES_JSON, download_voice
from .voice import _with_sentence_silence

_LOGGER = logging.getLogger()

_NUMBER_SETTINGS = {
    "speaker_id": int,
    "length_scale": float,
    "noise_scale": float,
    "noise_w_scale": float,
    "sentence_silence": float,
}
"""Settings of a synthesis request that are numbers, and their types."""


def main() -> None:
    """Run HTTP server."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", help="HTTP server host")
    parser.add_argument("--port", type=int, default=5000, help="HTTP server port")
    #
    parser.add_argument("-m", "--model", required=True, help="Path to Onnx model file")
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
    #
    parser.add_argument(
        "--sentence-silence",
        "--sentence_silence",
        type=float,
        default=0.0,
        help="Seconds of silence after each sentence",
    )
    #
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        action="append",
        help=(
            "Data directory to check for downloaded models; may be repeated "
            "(default: current directory)"
        ),
    )
    parser.add_argument(
        "--download-dir",
        "--download_dir",
        help="Path to download voices (default: first data dir)",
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
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    if not args.data_dir:
        # Not a default of the argument: "append" would add to it, so the
        # current directory would always come first.
        args.data_dir = [str(Path.cwd())]

    _LOGGER.debug(args)

    if not args.download_dir:
        # Download voices to first data directory if not specified
        args.download_dir = args.data_dir[0]
    elif args.download_dir not in args.data_dir:
        args.data_dir.append(args.download_dir)

    download_dir = Path(args.download_dir)

    # Download voice if file doesn't exist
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

    default_model_id = model_path.stem

    # Load voice
    default_voice = PiperVoice.load(
        model_path,
        use_cuda=args.cuda,
        include_alignments=True,
        download_dir=args.extra_models_dir,
    )
    loaded_voices: Dict[str, PiperVoice] = {default_model_id: default_voice}

    # Create web server.
    # Images live in the "img" directory and are served under "/img".
    app = Flask(__name__, static_folder="img", static_url_path="/img")

    # Info about the most recently synthesized utterance (for the web page).
    last_synthesis: Dict[str, Any] = {}

    @app.route("/", methods=["GET"])
    def app_index() -> str:
        """Web page for testing a voice in the browser."""
        return render_template("index.html")

    @app.route("/health", methods=["GET"])
    def app_health() -> Dict[str, Any]:
        """Health check that does no work, so clients can poll it cheaply.

        Outputs a JSON object with the format:
        { "status": "healthy" }
        """
        return {"status": "healthy"}

    def voice_defaults(voice: PiperVoice) -> Dict[str, Any]:
        """Default synthesis settings for a voice.

        The voice config supplies the defaults; command-line arguments override
        them.
        """
        return {
            "speaker_id": (
                args.speaker
                if args.speaker is not None
                else voice.config.default_speaker_id
            ),
            "length_scale": (
                args.length_scale
                if args.length_scale is not None
                else voice.config.length_scale
            ),
            "noise_scale": (
                args.noise_scale
                if args.noise_scale is not None
                else voice.config.noise_scale
            ),
            "noise_w_scale": (
                args.noise_w_scale
                if args.noise_w_scale is not None
                else voice.config.noise_w_scale
            ),
            "sentence_silence": args.sentence_silence,
        }

    def voice_speakers(voice: PiperVoice) -> List[Dict[str, Any]]:
        """Speakers of a voice, ordered by id.

        Speakers that the voice does not name get a numbered placeholder.
        """
        speaker_names: Dict[int, str] = {
            speaker_id: speaker
            for speaker, speaker_id in voice.config.speaker_id_map.items()
        }
        return [
            {
                "id": speaker_id,
                "name": speaker_names.get(speaker_id, f"Speaker {speaker_id}"),
            }
            for speaker_id in range(voice.config.num_speakers)
        ]

    @app.route("/info", methods=["GET"])
    def app_info() -> Dict[str, Any]:
        """Info about the current voice and most recently synthesized utterance.

        Outputs a JSON object with the format:
        {
          "voice": {
            "name": "<voice name>",
            "language": "<espeak voice/alphabet>",
            "num_speakers": <number of speakers>,
            "speakers": [
              { "id": <speaker id>, "name": "<speaker name>" },
              ...
            ],
            "defaults": {                      (settings used when none are given)
              "speaker_id": <speaker id>,
              "length_scale": <length scale>,
              "noise_scale": <noise scale>,
              "noise_w_scale": <noise w scale>,
              "sentence_silence": <seconds of silence between sentences>
            }
          },
          "last": {                            (null until something is synthesized)
            "text": "<synthesized text>",
            "synthesize_seconds": <wall-clock synthesis time>,
            "phonemes": ["<phoneme>", ...],
            "alignments": [
              { "phoneme": "<phoneme>", "seconds": <duration> },
              ...
            ]
          }
        }
        """
        return {
            "voice": {
                "name": default_model_id,
                "language": default_voice.config.espeak_voice,
                "num_speakers": default_voice.config.num_speakers,
                "speakers": voice_speakers(default_voice),
                "defaults": voice_defaults(default_voice),
            },
            "last": last_synthesis or None,
        }

    @app.route("/voices", methods=["GET"])
    def app_voices() -> Dict[str, Any]:
        """List downloaded voices.

        Outputs a JSON object with the format:
        {
          "<voice name>": { <voice config> },
          ...
        }

        for each voice in your data directories.
        """
        voices_dict: Dict[str, Any] = {}
        config_paths: List[Path] = [Path(f"{model_path}.json")]

        for data_dir in args.data_dir:
            for onnx_path in Path(data_dir).glob("*.onnx"):
                config_path = Path(f"{onnx_path}.json")
                if config_path.exists():
                    config_paths.append(config_path)

        for config_path in config_paths:
            model_id = config_path.name.removesuffix(".onnx.json")
            if model_id in voices_dict:
                continue

            with open(config_path, "r", encoding="utf-8") as config_file:
                voices_dict[model_id] = json.load(config_file)

        return voices_dict

    @app.route("/all-voices", methods=["GET"])
    def app_all_voices() -> Dict[str, Any]:
        """List all Piper voices.

        Outputs voices.json from the piper-voices repo on HuggingFace.
        See: https://huggingface.co/rhasspy/piper-voices
        """
        with urlopen(VOICES_JSON) as response:
            return json.load(response)

    def request_data(required_field: str) -> Dict[str, Any]:
        """Accept raw JSON from command-line clients even without a JSON content type."""
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            abort(400, description="Expected a JSON object")

        value = data.get(required_field)
        if not isinstance(value, str) or not value.strip():
            abort(400, description=f"{required_field} must be a non-empty string")

        data[required_field] = value.strip()
        return data

    def synthesis_data() -> Dict[str, Any]:
        """Request data with null settings left out and numbers converted."""
        data = {k: v for k, v in request_data("text").items() if v is not None}

        for field in ("voice", "speaker"):
            if isinstance(data.get(field), (list, dict)):
                abort(400, description=f"{field} must be a string")

        for field, number_type in _NUMBER_SETTINGS.items():
            if field not in data:
                continue

            try:
                data[field] = number_type(data[field])
                is_valid = math.isfinite(data[field])
            except (TypeError, ValueError, OverflowError):
                is_valid = False

            if not is_valid:
                abort(400, description=f"{field} must be a number")

        return data

    @app.route("/download", methods=["POST"])
    def app_download() -> str:
        """Download a voice.

        Downloads the .onnx and .onnx.json file from piper-voices repo on HuggingFace.
        See: https://huggingface.co/rhasspy/piper-voices

        Expects a JSON object with the format:
        {
          "voice": "<voice name>",   (required)
          "force_redownload": false  (optional)
        }

        Returns the name of the voice.
        Voice format must be <language>-<name>-<quality> like "en_US-lessac-medium".
        """
        data = request_data("voice")
        model_id = data["voice"]

        force_redownload = data.get("force_redownload", False)
        return download_voice(model_id, download_dir, force_redownload=force_redownload)

    @app.route("/synthesize", methods=["POST"])
    def app_synthesize() -> Response:
        """Synthesize audio from text.

        Expects a JSON object with the format:
        {
          "text": "Text to speak.",      (required)
          "voice": "<voice name>",       (optional)
          "speaker": "<speaker name>",   (optional)
          "speaker_id": <speaker id>,    (optional, overrides speaker)
          "length_scale": 1.0,           (optional)
          "noise_scale": 0.667,          (optional)
          "noise_w_scale": 0.8,          (optional)
          "sentence_silence": 0.0        (optional, seconds)
        }

        Anything left out or null falls back to the command-line arguments, and
        then to the voice config. See /info for the defaults of the current voice.
        """
        data = synthesis_data()
        text = data["text"]

        _LOGGER.debug(data)

        model_id = data.get("voice", default_model_id)
        voice = loaded_voices.get(model_id)
        if voice is None:
            for data_dir in args.data_dir:
                maybe_model_path = Path(data_dir) / f"{model_id}.onnx"
                if maybe_model_path.is_file():
                    _LOGGER.debug("Loading voice %s", model_id)
                    voice = PiperVoice.load(
                        maybe_model_path,
                        use_cuda=args.cuda,
                        include_alignments=True,
                        download_dir=args.extra_models_dir,
                    )
                    loaded_voices[model_id] = voice
                    break

        if voice is None:
            _LOGGER.warning("Voice not found: %s. Using default voice.", model_id)
            voice = default_voice

        defaults = voice_defaults(voice)

        speaker_id: Optional[int] = data.get("speaker_id")
        if (speaker_id is None) and (voice.config.num_speakers > 1):
            speaker = data.get("speaker")
            if speaker:
                speaker_id = voice.config.speaker_id_map.get(speaker)
                if speaker_id is None:
                    _LOGGER.warning(
                        "Speaker not found: '%s' in %s",
                        speaker,
                        voice.config.speaker_id_map.keys(),
                    )

            if speaker_id is None:
                speaker_id = defaults["speaker_id"]

        if (speaker_id is not None) and not 0 <= speaker_id < voice.config.num_speakers:
            _LOGGER.warning(
                "Speaker id out of range: %s (voice has %s speaker(s))",
                speaker_id,
                voice.config.num_speakers,
            )
            speaker_id = 0

        syn_config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=data.get("length_scale", defaults["length_scale"]),
            noise_scale=data.get("noise_scale", defaults["noise_scale"]),
            noise_w_scale=data.get("noise_w_scale", defaults["noise_w_scale"]),
            sentence_silence=data.get("sentence_silence", defaults["sentence_silence"]),
        )

        _LOGGER.debug("Synthesizing text: '%s' with config=%s", text, syn_config)
        phonemes: List[str] = []
        alignments: List[Dict[str, Any]] = []
        start_time = time.monotonic()
        with io.BytesIO() as wav_io:
            wav_file: wave.Wave_write = wave.open(wav_io, "wb")
            with wav_file:
                # Set up front so that text without speech still gives a valid WAV
                wav_file.setframerate(voice.config.sample_rate)
                wav_file.setsampwidth(2)
                wav_file.setnchannels(1)
                for audio_chunk in _with_sentence_silence(
                    voice.synthesize(text, syn_config, include_alignments=True),
                    syn_config,
                ):
                    wav_file.writeframes(audio_chunk.audio_int16_bytes)

                    # Collect phonemes/alignments for the web page
                    phonemes.extend(audio_chunk.phonemes)
                    for alignment in audio_chunk.phoneme_alignments or []:
                        alignments.append(
                            {
                                "phoneme": alignment.phoneme,
                                "seconds": alignment.num_samples
                                / audio_chunk.sample_rate,
                            }
                        )

            synthesize_seconds = time.monotonic() - start_time
            last_synthesis.clear()
            last_synthesis.update(
                text=text,
                synthesize_seconds=synthesize_seconds,
                phonemes=phonemes,
                alignments=alignments,
            )

            return Response(wav_io.getvalue(), mimetype="audio/wav")

    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
