"""Smoke-test the standalone CLI with the repository's silent ONNX voice."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SAMPLES_PER_UTTERANCE = 22050


def main() -> None:
    executable, model, espeak_data = map(Path, sys.argv[1:])
    command = [
        str(executable.resolve()),
        "--model",
        str(model.resolve()),
        "--espeak_data",
        str(espeak_data.resolve()),
    ]

    def run(
        args: list[str], text: bytes, cwd: str
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            command + args,
            input=text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            timeout=30,
            check=False,
        )

    with tempfile.TemporaryDirectory() as cwd:
        # The bundled test model produces 22050 zero-valued samples per sentence.
        expected = bytes(SAMPLES_PER_UTTERANCE * 2)
        for flag in ("--output_raw", "--output-raw"):
            result = run([flag], b"hello\nhello\n", cwd)
            if result.returncode or result.stdout != expected * 2:
                raise AssertionError(
                    f"{flag}: status={result.returncode}, "
                    f"bytes={len(result.stdout)}, stderr={result.stderr!r}"
                )

        # Ensure raw mode also works with JSON input and keeps stdout binary.
        result = run(
            ["--output_raw", "--json-input"], b'{"text":"hello","speaker_id":0}\n', cwd
        )
        if result.returncode or result.stdout != expected:
            raise AssertionError(f"JSON raw output failed: {result.stderr!r}")

        # Per-line filenames would mix text into a raw stream, so reject them.
        result = run(
            ["--output_raw", "--json-input"],
            b'{"text":"hello","output_file":"unexpected.wav"}\n',
            cwd,
        )
        if result.returncode == 0 or result.stdout or list(Path(cwd).iterdir()):
            raise AssertionError("Raw mode accepted a JSON output_file override")

        # Existing stdout WAV output is still IEEE float32, not raw PCM16.
        # Put a literal LF byte in the WAV sample-rate field. On Windows,
        # text-mode stdout would turn it into CRLF and corrupt the header.
        config = json.loads(
            Path(str(model.resolve()) + ".json").read_text(encoding="utf-8")
        )
        sample_rate = 22026  # 0x560a (little-endian begins with LF)
        config["audio"]["sample_rate"] = sample_rate
        config_path = Path(cwd) / "test_voice.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        result = run(["--config", str(config_path), "-f", "-"], b"hello\n", cwd)
        config_path.unlink()
        data = result.stdout
        if (
            result.returncode
            or data[:4] != b"RIFF"
            or data[8:12] != b"WAVE"
            or data[20:22] != b"\x03\x00"
            or data[24:28] != struct.pack("<I", sample_rate)
            or len(data) != 44 + SAMPLES_PER_UTTERANCE * 4
        ):
            raise AssertionError(f"WAV stdout changed: {result.stderr!r}")
        if list(Path(cwd).iterdir()):
            raise AssertionError("Unexpected output files were created")


if __name__ == "__main__":
    main()
