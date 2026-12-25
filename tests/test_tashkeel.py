"""Tests for libtashkeel (Arabic diacritization).

See: https://github.com/mush42/libtashkeel
"""

import unicodedata

import pytest

from piper_tts import tashkeel
from piper_tts.tashkeel import ARABIC_DIACRITICS, TashkeelDiacritizer


@pytest.fixture(name="diacritizer", scope="session")
def diacritizer_fixture() -> TashkeelDiacritizer:
    return TashkeelDiacritizer()


@pytest.mark.parametrize(
    ("input_text", "expected_text"),
    (
        (
            ("بسم الله الرحمن الرحيم", "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيم"),  # from libtashkeel
            ("ذهب الطالب إلى المدرسة", "ذَهَبَ الطَّالِبُ إِلَى الْمَدْرَسَةِ"),  # from ChatGPT
        )
    ),
)
def test_tashkeel(diacritizer, input_text: str, expected_text: str) -> None:
    """Test diacritization."""
    actual_text = diacritizer(input_text, taskeen_threshold=0.8)
    assert normalize(actual_text) == normalize(expected_text)


def strip_diacritics(text: str) -> str:
    """Remove Arabic diacritics."""
    return "".join(c for c in text if c not in ARABIC_DIACRITICS)


def test_long_text_is_diacritized_in_sentence_chunks(
    diacritizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text over CHAR_LIMIT is cut at sentence ends instead of raising.

    A paragraph of a few thousand sentences passed to ``PiperVoice.synthesize``
    reaches the diacritizer in one piece, so the limit is lowered to keep the
    test short.
    """
    sentences = [
        "ذهب الطالب إلى المدرسة.",
        "بسم الله الرحمن الرحيم؟",
        "اللغة العربية من أقدم اللغات السامية.",
    ]
    text = "\n".join(sentences * 3)
    monkeypatch.setattr(tashkeel, "CHAR_LIMIT", 40)

    actual_text = diacritizer(text)

    assert strip_diacritics(actual_text) == text
    # No two sentences fit in 40 characters, so each one is its own chunk and
    # the output is their diacritized forms joined by the original line breaks.
    assert actual_text == "\n".join(diacritizer(s) for s in sentences * 3)


@pytest.mark.parametrize("separator", ("\n", "\t", "\u00a0", "\r\n"))
def test_whitespace_is_kept_and_does_not_join_words(
    diacritizer, separator: str
) -> None:
    """Whitespace the model has no id for must not glue the words together.

    "ثم\\nذهب الطالب" was diacritized as "ثمذهب الطالب" (the line break was
    dropped before inference), so the first word came back as "ثَمَ" instead of
    "ثُمَّ" and the next one changed too.
    """
    text = f"ثم{separator}ذهب الطالب"
    with_space = diacritizer("ثم ذهب الطالب")

    actual_text = diacritizer(text)

    assert strip_diacritics(actual_text) == text
    assert actual_text == with_space.replace(" ", separator, 1)


def test_split_long_text_without_sentence_end() -> None:
    """A sentence over the limit is cut at spaces, and nothing is lost."""
    text = "ذهب الطالب إلى المدرسة " * 10
    chunks = tashkeel._split_long_text(text, 50)  # pylint: disable=protected-access

    assert "".join(chunks) == text
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert len(chunks) > 1


def normalize(text: str) -> str:
    """Normalize Unicode and strip trailing diacritic if present."""
    text = unicodedata.normalize("NFC", text)
    if text and text[-1] in ARABIC_DIACRITICS:
        text = text[:-1]
    return text
