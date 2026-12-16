"""espeak-ng data directories whose path is not ASCII.

espeak-ng opens its data with the C runtime's narrow file functions, which on
Windows read the path in the code page of the LC_CTYPE locale. espeak-ng
looked for the data directory under Python's locale (the ANSI code page) and
only then switched to UTF-8 to open the files, so a data directory under, say,
C:\\Users\\José was not found. espeak-ng fell back to the directory the wheel
was built in, then exited the process.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR

# Runs in a subprocess: espeak-ng calls exit() when it can't load its data, and
# it is initialized once per process.
_SCRIPT = """
import sys

from piper_tts import espeakbridge
from piper_tts.phonemize_espeak import EspeakPhonemizer

phonemizer = EspeakPhonemizer(sys.argv[1])
(sentence,) = phonemizer.phonemize("en-us", "hello")
sys.stdout.buffer.write("".join(sentence).encode("utf-8"))

# The copy has English only. A voice from a full data directory (the one
# espeak-ng falls back to) must not be found.
try:
    espeakbridge.set_voice("de")
except RuntimeError:
    pass
else:
    sys.exit("espeak-ng loaded a voice that is not in the given data directory")
"""


def _copy_english_data(data_dir: Path) -> None:
    (data_dir / "lang" / "gmw").mkdir(parents=True)
    for name in (
        "phondata",
        "phondata-manifest",
        "phonindex",
        "phontab",
        "intonations",
        "en_dict",
        "lang/gmw/en-US",
    ):
        shutil.copy(ESPEAK_DATA_DIR / name, data_dir / name)


def _windows_short_path(path: Path) -> str:
    import ctypes  # pylint: disable=import-outside-toplevel

    buffer = ctypes.create_unicode_buffer(32768)
    get_short_path_name = ctypes.windll.kernel32.GetShortPathNameW  # type: ignore
    if get_short_path_name(str(path), buffer, len(buffer)) == 0:
        return str(path)

    return buffer.value


@pytest.mark.parametrize(
    "dir_name",
    [
        # In the ANSI code page of Western European Windows (1252)
        "données",
        # In no single-byte code page
        "語音",
    ],
)
def test_non_ascii_data_dir(tmp_path: Path, dir_name: str) -> None:
    data_dir = tmp_path / dir_name / "espeak-ng-data"
    _copy_english_data(data_dir)

    # Without a UTF-8 locale (before Windows 10 version 1803), the path must
    # be in the ANSI code page or have an 8.3 short name
    if (sys.platform == "win32") and (not _windows_short_path(data_dir).isascii()):
        try:
            str(data_dir).encode("mbcs", "strict")
        except UnicodeEncodeError:
            pytest.skip("not in the ANSI code page, and the volume has no 8.3 names")

    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(data_dir)],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert result.stdout.decode("utf-8") == "həlˈoʊ"
