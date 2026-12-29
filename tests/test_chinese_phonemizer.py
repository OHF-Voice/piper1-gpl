"""Tests for Chinese phonemization."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch
from urllib.error import ContentTooShortError

import pytest

from piper_tts import download_voices

if TYPE_CHECKING:
    # Real names for type checking, which doesn't need the deps installed.
    from piper_tts import phonemize_chinese
    from piper_tts.phonemize_chinese import ChinesePhonemizer, phonemes_to_ids
else:
    # Chinese phonemization requires the optional [zh] dependencies (g2pW, ...).
    # Skip the whole module if they are not installed.
    phonemize_chinese = pytest.importorskip("piper_tts.phonemize_chinese")
    ChinesePhonemizer = phonemize_chinese.ChinesePhonemizer
    phonemes_to_ids = phonemize_chinese.phonemes_to_ids

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

TEST_DIR = Path(__file__).parent
REPO_DIR = TEST_DIR.parent
LOCAL_DIR = REPO_DIR / "local"
MODEL_DIR = LOCAL_DIR / "g2pW"


@pytest.fixture(name="phonemizer", scope="session")
def phonemizer_fixture() -> ChinesePhonemizer:
    return ChinesePhonemizer(model_dir=MODEL_DIR)


def test_phonemize(phonemizer: ChinesePhonemizer) -> None:
    phonemes = phonemizer.phonemize("卡尔普陪外孙玩滑梯。 假语村言别再拥抱我。")
    assert phonemes == [
        [
            "k",
            "a",
            "3",
            #
            "Ø",
            "er",
            "3",
            #
            "p",
            "u",
            "3",
            #
            "p",
            "ei",
            "2",
            #
            "w",
            "ai",
            "4",
            #
            "s",
            "un",
            "1",
            #
            "w",
            "an",
            "2",
            #
            "h",
            "ua",
            "2",
            #
            "t",
            "i",
            "1",
            #
            "。",
        ],
        [
            "j",
            "ia",
            "3",
            #
            "y",
            "u",
            "3",
            #
            "c",
            "un",
            "1",
            #
            "y",
            "an",
            "2",
            #
            "b",
            "ie",
            "2",
            #
            "z",
            "ai",
            "4",
            #
            "y",
            "ong",
            "3",
            #
            "b",
            "ao",
            "4",
            #
            "w",
            "o",
            "3",
            #
            "。",
        ],
    ]

    assert phonemes_to_ids(phonemes[0]) == [
        BOS_ID,
        # k a 3
        13,
        27,
        66,
        PAD_ID,
        # Ø er 3
        3,
        62,
        66,
        PAD_ID,
        # p u 3
        5,
        49,
        66,
        PAD_ID,
        # p ei 2
        5,
        31,
        65,
        PAD_ID,
        # w ai 4
        26,
        30,
        67,
        PAD_ID,
        # s un 1
        24,
        55,
        64,
        PAD_ID,
        # w an 2
        26,
        34,
        65,
        PAD_ID,
        # h ua 2
        14,
        50,
        65,
        PAD_ID,
        # t i 1
        9,
        39,
        64,
        PAD_ID,
        # 。
        69,
        #
        PAD_ID,
        EOS_ID,
    ]


@pytest.mark.parametrize(
    ("number_text", "word_text"),
    [
        # ------------------------
        # Basic integers
        # ------------------------
        ("我有123个苹果。", "我有一百二十三个苹果。"),
        ("他住在45楼，旁边是7号房间。", "他住在四十五楼，旁边是七号房间。"),
        # ------------------------
        # Negative / signed numbers
        # ------------------------
        ("今天室外温度是-5度。", "今天室外温度是负五度。"),
        (
            "股票下跌了-12点，指数变成3498点。",
            "股票下跌了负十二点，指数变成三千四百九十八点。",
        ),
        # ------------------------
        # Decimals
        # ------------------------
        ("这个房间面积是12.5平方米。", "这个房间面积是十二点五平方米。"),
        ("汽油价格涨到7.89元。", "汽油价格涨到七点八九元。"),
        # ------------------------
        # Mixed alphanumeric
        # ------------------------
        ("请打开5G网络。", "请打开五G网络。"),
        ("他买了一台4K电视。", "他买了一台四K电视。"),
        ("密码是123ABC。", "密码是一百二十三ABC。"),
        # ------------------------
        # Edge cases: punctuation / boundaries
        # ------------------------
        ("他跑了3000米，花了15分钟。", "他跑了三千米，花了十五分钟。"),
        ("总共是98.76%，差不多。", "总共是九十八点七六%，差不多。"),
        ("前面有0个人，后面有10个人。", "前面有零个人，后面有十个人。"),
    ],
)
def test_numbers_to_words(
    phonemizer: ChinesePhonemizer, number_text: str, word_text: str
) -> None:
    assert phonemizer.phonemize(number_text) == phonemizer.phonemize(word_text)


def test_uppercase_letters(phonemizer: ChinesePhonemizer) -> None:
    """Phoneme ids only exist for lowercase letters, so capitals are lowercased."""
    assert phonemizer.phonemize("Let us pass on.") == [list("let us pass on.")]
    assert phonemizer.phonemize("密码是ABC。") == phonemizer.phonemize("密码是abc。")


def test_interrupted_model_download(tmp_path: Path) -> None:
    """A model cut short by a dropped connection must not count as downloaded."""
    files = {"g2pw.onnx": bytes(range(256)) * 100, "config.py": b"window_size = 32"}
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz", compresslevel=0) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    def respond(data: bytes) -> io.BytesIO:
        response = io.BytesIO(data)
        setattr(response, "headers", {"Content-Length": str(len(archive.getvalue()))})
        return response

    model_dir = tmp_path / "g2pW"
    with patch.object(download_voices, "urlopen") as urlopen:
        urlopen.return_value = respond(archive.getvalue()[:10000])
        with pytest.raises(ContentTooShortError):
            phonemize_chinese.download_model(model_dir)

        assert not list(model_dir.iterdir())

        # The next start downloads again, and the one after uses that model
        urlopen.return_value = respond(archive.getvalue())
        phonemize_chinese.download_model(model_dir)
        phonemize_chinese.download_model(model_dir)
        assert urlopen.call_count == 2

    assert {path.name: path.read_bytes() for path in model_dir.iterdir()} == files


def test_works_without_torch() -> None:
    """Chinese phonemization must not need torch.

    piper_tts.g2pw_onnx exists to keep torch out of the [zh] extra, which stays true
    only as long as nothing imports g2pw.api -- or g2pw at all, since its
    __init__ imports api. Asserting "torch not in sys.modules" would not catch a
    regression here, because transformers imports torch whenever it happens to
    be installed. So torch is made unimportable instead: setting sys.modules
    entries to None makes find_spec() return None and `import` raise, exactly as
    if the packages were absent.

    Runs in a subprocess because it has to mutate the import system.
    """
    code = (
        "import sys;"
        "sys.modules['torch'] = None;"
        "sys.modules['torchaudio'] = None;"
        "sys.modules['torchvision'] = None;"
        "from piper_tts.phonemize_chinese import ChinesePhonemizer;"
        f"p = ChinesePhonemizer(model_dir={str(MODEL_DIR)!r});"
        "phonemes = p.phonemize('卡尔普陪外孙玩滑梯。');"
        "assert phonemes[0][:3] == ['k', 'a', '3'], phonemes;"
        "assert 'g2pw' not in sys.modules, 'g2pw was imported; it imports torch'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert (
        result.returncode == 0
    ), f"Chinese phonemization failed without torch\n{result.stderr}"
