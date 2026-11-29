"""Typographic minus must be expanded like the ASCII minus sign."""

import pytest

phonemize_chinese = pytest.importorskip("piper.phonemize_chinese")
ChinesePhonemizer = phonemize_chinese.ChinesePhonemizer


def _numbers_to_words(text: str) -> str:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")
    return phonemizer._numbers_to_words(text)


def test_typographic_minus_in_a_number() -> None:
    assert _numbers_to_words("温度是−7度。") == "温度是负七度。"


def test_typographic_minus_in_a_percentage() -> None:
    assert _numbers_to_words("增长率是−7%。") == "增长率是百分之负七。"
