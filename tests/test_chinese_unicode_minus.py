"""Typographic minus must be expanded like the ASCII minus sign."""

from importlib.util import find_spec

import pytest

if find_spec("unicode_rbnf") is None:
    pytest.skip("unicode-rbnf is not installed", allow_module_level=True)


def _numbers_to_words(text: str) -> str:
    from unicode_rbnf import RbnfEngine

    from piper_tts.phonemize_chinese import ChinesePhonemizer

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")
    return phonemizer._numbers_to_words(text)


def test_typographic_minus_in_a_number() -> None:
    assert _numbers_to_words("温度是−7度。") == "温度是负七度。"
    assert _numbers_to_words("−10至−7") == "负十至负七"


def test_typographic_minus_in_a_percentage() -> None:
    assert _numbers_to_words("增长率是−7%。") == "增长率是百分之负七。"


def test_nonnumeric_minus_is_preserved() -> None:
    assert _numbers_to_words("A−B") == "A−B"


def test_typographic_minus_in_celsius_means_below_zero() -> None:
    assert _numbers_to_words("−7°C") == "零下七度"


def test_minus_between_numbers_stays_literal() -> None:
    assert _numbers_to_words("10−7=3") == "十−七=三"
