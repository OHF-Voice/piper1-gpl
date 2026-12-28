"""Thai baht and percent patterns match only valid numbers."""

from types import SimpleNamespace

import pytest

from piper_tts.phonemize_thai import ThaiPhonemizer


def _phonemizer_with_stub_numbers() -> ThaiPhonemizer:
    phonemizer = ThaiPhonemizer.__new__(ThaiPhonemizer)
    phonemizer.number_engine = SimpleNamespace(
        format_number=lambda text: SimpleNamespace(text=f"<{text}>")
    )
    return phonemizer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ราคา ฿50.", "ราคา <50> บาท."),
        ("ราคา ฿100.50.", "ราคา <100.50> บาท."),
        ("ราคา ฿50...", "ราคา <50> บาท..."),
        ("ราคา ฿1,250.50.", "ราคา <1250.50> บาท."),
        ("ราคา ฿-50.", "ราคา <-50> บาท."),
        ("฿ 100.", "<100> บาท."),
        ("฿50", "<50> บาท"),
        ("฿50.50", "<50.50> บาท"),
        ("฿...", "฿..."),
        ("฿.", "฿."),
    ],
)
def test_baht_keeps_trailing_period_and_requires_digits(
    text: str, expected: str
) -> None:
    phonemizer = _phonemizer_with_stub_numbers()
    assert phonemizer._numbers_to_words(text) == expected  # pylint: disable=protected-access


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ลด 25%.", "ลด <25> เปอร์เซ็นต์."),
        ("ลด 25.5%.", "ลด <25.5> เปอร์เซ็นต์."),
        ("ลด -12.5%.", "ลด <-12.5> เปอร์เซ็นต์."),
        ("1,250%", "<1250> เปอร์เซ็นต์"),
        ("ลด 10-20%", "ลด <10>-<20> เปอร์เซ็นต์"),
        (".%", ".%"),
        ("50.%", "<50>.%"),
    ],
)
def test_percent_requires_valid_number(text: str, expected: str) -> None:
    phonemizer = _phonemizer_with_stub_numbers()
    assert phonemizer._numbers_to_words(text) == expected  # pylint: disable=protected-access
