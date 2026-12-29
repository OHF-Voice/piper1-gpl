"""Celsius temperatures keep the whole number, including the fraction."""

import pytest

phonemize_chinese = pytest.importorskip("piper_tts.phonemize_chinese")
ChinesePhonemizer = phonemize_chinese.ChinesePhonemizer


def test_decimal_celsius_keeps_the_whole_number() -> None:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")

    assert phonemizer._numbers_to_words("现在是7.5°C。") == "现在是七点五度。"
    assert phonemizer._numbers_to_words("现在是-7.5°C。") == "现在是零下七点五度。"
    assert phonemizer._numbers_to_words("现在是−3.5°C。") == "现在是零下三点五度。"
    assert phonemizer._numbers_to_words("现在是98.6 °C。") == "现在是九十八点六度。"
    assert (
        phonemizer._numbers_to_words("面积是12.5平方米，温度是7.5°C。")
        == "面积是十二点五平方米，温度是七点五度。"
    )
    # Integers stay on the same path.
    assert phonemizer._numbers_to_words("现在是7°C。") == "现在是七度。"
    assert phonemizer._numbers_to_words("现在是-7°C。") == "现在是零下七度。"
    assert phonemizer._numbers_to_words("现在是7℃。") == "现在是七度。"


def test_hyphen_between_numbers_is_not_a_minus() -> None:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")

    # The dash is a short pause in the phoneme id map; a hyphen has no id.
    for text in ("需要3-5天。", "需要３-５天。"):
        assert phonemizer._numbers_to_words(text) == "需要三—五天。"
    for text in ("气温10-20℃。", "气温１０-20℃。"):
        assert phonemizer._numbers_to_words(text) == "气温十—二十度。"
    assert phonemizer._numbers_to_words("气温10℃-20℃。") == "气温十度—二十度。"
    assert phonemizer._numbers_to_words("增长5%-10%。") == "增长百分之五—百分之十。"
    assert phonemizer._numbers_to_words("波音747-400") == "波音七百四十七—四百"
    assert phonemizer._numbers_to_words("A-1") == "A—一"
    # A minus sign is still read as one.
    assert phonemizer._numbers_to_words("从-7到-3") == "从负七到负三"
    assert phonemizer._numbers_to_words("从-7℃到-3℃") == "从零下七度到零下三度"
    assert phonemizer._numbers_to_words("-10--7") == "负十—负七"
    assert phonemizer._numbers_to_words("增长-7%") == "增长百分之负七"


def test_thousands_separators_keep_the_number_whole() -> None:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")

    whole = phonemizer._numbers_to_words("1400000")
    assert phonemizer._numbers_to_words("1,400,000") == whole
    assert phonemizer._numbers_to_words("价格是1,250.5元") == "价格是一千二百五十点五元"
    # Commas in a list still separate numbers.
    assert phonemizer._numbers_to_words("1,2,3") == "一,二,三"
    assert phonemizer._numbers_to_words("2024,2025") == phonemizer._numbers_to_words(
        "2024"
    ) + "," + phonemizer._numbers_to_words("2025")


def test_fullwidth_decimal_point_in_numbers() -> None:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")

    assert phonemizer._numbers_to_words("气温是-7．5℃。") == "气温是零下七点五度。"
    assert phonemizer._numbers_to_words("增长12．5％") == "增长百分之十二点五"
    assert phonemizer._numbers_to_words("第3．结束") == "第三．结束"
