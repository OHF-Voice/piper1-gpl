"""Full-width decimal points are not sentence boundaries in Japanese."""

from piper_tts.phonemize_japanese import _split_sentences


def test_fullwidth_decimal_point_does_not_split_sentence() -> None:
    assert _split_sentences("価格は1．5です。") == ["価格は1．5です。"]
    assert _split_sentences("1．5と2．0。次。") == ["1．5と2．0。", "次。"]
    assert _split_sentences("１．５です。") == ["１．５です。"]


def test_fullwidth_period_after_a_number_ends_the_sentence() -> None:
    assert _split_sentences("価格は５．次。") == ["価格は５．", "次。"]
