"""Read a calendar year digit by digit, but a month and day as quantities."""

import pytest

phonemize_chinese = pytest.importorskip("piper_tts.phonemize_chinese")
ChinesePhonemizer = phonemize_chinese.ChinesePhonemizer


def test_chinese_calendar_dates() -> None:
    from unicode_rbnf import RbnfEngine

    phonemizer = ChinesePhonemizer.__new__(ChinesePhonemizer)
    phonemizer.number_engine = RbnfEngine.for_language("zh")
    expand = phonemizer._numbers_to_words

    assert expand("日期是2024-02-29。") == "日期是二零二四年二月二十九日。"
    assert expand("到2001年1月9日为止") == "到二零零一年一月九日为止"
    assert expand("2025-12-31至2026年01月01日") == (
        "二零二五年十二月三十一日至二零二六年一月一日"
    )

    # Invalid dates, product codes and ordinary ranges keep the old reading.
    assert expand("2023-02-29") == expand("2023") + "—二—二十九"
    assert expand("A2024-02-29") == "A" + expand("2024") + "—二—二十九"
    assert expand("2024-02-29-1") == expand("2024") + "—二—二十九—一"
    assert expand("3-5天") == "三—五天"
    assert expand("2000年后") == "二千年后"
