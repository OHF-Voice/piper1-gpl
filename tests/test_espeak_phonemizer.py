import os
import subprocess
import sys
from pathlib import Path

from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR, EspeakPhonemizer

from . import EN_US_VOWEL_CLUSTERS

_INITIALIZE_SCRIPT = """
import sys
from piper_tts.phonemize_espeak import EspeakPhonemizer
EspeakPhonemizer(sys.argv[1])
"""


def test_phonemize() -> None:
    """Sanity check for phonemizer."""
    phonemizer = EspeakPhonemizer()
    assert phonemizer.phonemize("en-us", "test") == [
        ["t", "ˈ", "ɛ", "s", "t"],
    ]


def test_vowel_clusters() -> None:
    """Test merging vowel clusters (diphthongs)."""
    phonemizer = EspeakPhonemizer()

    # my
    assert phonemizer.phonemize("en-us", "my") == [
        ["m", "ˈ", "a", "ɪ"],
    ]
    assert phonemizer.phonemize("en-us", "my", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["m", "ˈ", "aɪ"],
    ]

    # cow
    assert phonemizer.phonemize("en-us", "cow") == [
        ["k", "ˈ", "a", "ʊ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "cow", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["k", "ˈ", "aʊ"],
    ]

    # toy
    assert phonemizer.phonemize("en-us", "toy") == [
        ["t", "ˈ", "ɔ", "ɪ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "toy", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["t", "ˈ", "ɔɪ"],
    ]

    # day
    assert phonemizer.phonemize("en-us", "day") == [
        ["d", "ˈ", "e", "ɪ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "day", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["d", "ˈ", "eɪ"],
    ]

    # no
    assert phonemizer.phonemize("en-us", "no") == [
        ["n", "ˈ", "o", "ʊ"],
    ]
    assert phonemizer.phonemize("en-us", "no", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["n", "ˈ", "oʊ"],
    ]


def test_vowel_clusters_without_terminator() -> None:
    """Clusters are merged even when text has no final sentence terminator."""
    phonemizer = EspeakPhonemizer()

    # "my" with no punctuation still merges the trailing diphthong.
    assert phonemizer.phonemize("en-us", "my", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["m", "ˈ", "aɪ"],
    ]


def test_phonemizers_share_one_initialization() -> None:
    """Creating another phonemizer must not re-initialize espeak-ng under the
    first. Re-initializing freed the phoneme tables the current voice pointed
    into, so the next phonemize() read freed memory; under valgrind that was
    hundreds of invalid reads, and on CI a segfault."""
    first = EspeakPhonemizer()
    expected = first.phonemize("lt", "Labas, mama.")

    for _ in range(3):
        assert EspeakPhonemizer().phonemize("lt", "Labas, mama.") == expected

    assert first.phonemize("lt", "Labas, mama.") == expected


def test_switching_data_directory() -> None:
    """A different data directory tears espeak-ng down before initializing it
    again, rather than reloading over live state."""
    expected = EspeakPhonemizer().phonemize("en-us", "test")

    # Same directory, spelled differently, so the bridge sees a new one.
    other = EspeakPhonemizer(str(ESPEAK_DATA_DIR) + os.sep)
    assert other.phonemize("en-us", "test") == expected

    assert EspeakPhonemizer().phonemize("en-us", "test") == expected


def test_long_espeak_data_dir(tmp_path: Path) -> None:
    """Data dir is used as given, even when its path is long."""
    # espeak-ng sizes its data path buffer at 160 bytes off Linux and silently
    # falls back to the build-time default when the path does not fit.
    data_dir = tmp_path / ("d" * 200)
    data_dir.mkdir()

    # The directory is empty, so espeak-ng must fail on this exact path.
    # It exits the process on failure, hence the subprocess.
    result = subprocess.run(
        [sys.executable, "-c", _INITIALIZE_SCRIPT, str(data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert str(data_dir) in result.stderr


def test_kyrgyz_ipa_placeholders_patched() -> None:
    """ph_kyrgyz writes tS dZ S N X as ASCII; CMakeLists.txt patches them out.

    Uzbek imports ky/tS for "ch", so without the patch "choy" phonemizes to
    t S ˈ ɑ j and the `S` (not in the phoneme id map) is dropped in training.
    """
    phonemizer = EspeakPhonemizer()
    assert phonemizer.phonemize("uz", "choy") == [["t", "ʃ", "ˈ", "ɑ", "j"]]

    (kyrgyz,) = phonemizer.phonemize("ky", "чай жол шаар аң хат")
    assert not {"S", "Z", "N", "X"} & set(kyrgyz)
    assert {"ʃ", "ʒ", "ŋ", "χ"} <= set(kyrgyz)


def test_uzbek_n_before_gh_patched() -> None:
    """uz_rules read "ng" as ŋ before the letter gʻ; CMakeLists.txt adds "ngʻ".

    Without the patch "qoʻngʻiroq" phonemizes to q o ŋ ʔ ... and the gʻ (ʁ)
    is lost. The digraph "ng" on its own must still give ŋ.
    """
    phonemizer = EspeakPhonemizer()
    (bell,) = phonemizer.phonemize("uz", "qo'ng'iroq")
    assert "".join(bell) == "qonʁˈyɾɑq"

    (sea,) = phonemizer.phonemize("uz", "tong dengiz")
    assert "ŋ" in sea and "ʔ" not in sea


def test_get_phonemes_does_not_leak_clauses() -> None:
    """Each clause tuple is referenced only by the returned list.

    espeakbridge used to keep an extra reference to every clause it returned,
    so long-running servers grew without bound (issue #421). The baseline is a
    tuple built in Python and held the same way, so the check does not depend
    on how a given CPython version counts references.
    """
    from piper_tts import espeakbridge

    EspeakPhonemizer()  # initializes espeak-ng
    espeakbridge.set_voice("en-us")

    clauses = espeakbridge.get_phonemes("Hello, world. Is this a test? Yes!")
    assert len(clauses) > 1

    for clause in clauses:
        baseline_list = [(clause[0], clause[1], clause[2])]
        baseline = baseline_list[0]
        assert sys.getrefcount(clause) == sys.getrefcount(baseline)


def test_clause_that_is_not_a_sentence_end(monkeypatch) -> None:
    """espeak-ng ends a clause at the dot of an abbreviation ("Mr.") but does not
    mark it as a sentence end; its words must not run into the next clause's."""
    from piper_tts import espeakbridge

    monkeypatch.setattr(
        espeakbridge,
        "get_phonemes",
        lambda text: [("mˈɪstə", "", False), ("smˈɪθ kˈeɪm", ".", True)],
    )
    assert EspeakPhonemizer().phonemize("en-us", "Mr. Smith came.") == [
        list("mˈɪstə smˈɪθ kˈeɪm."),
    ]


def test_words_stay_apart_after_an_ellipsis() -> None:
    """espeak-ng ends a clause at "…" with no terminator and no sentence end.

    The phonemizer used to join that clause straight to the next one, so
    "still… Anna" became one word, stˈɪlˈænə (#291).
    """
    sentences = EspeakPhonemizer().phonemize("en-us", "I was still… Anna came.")
    assert "stˈɪl ˈænə" in "".join(sentences[0])


def test_assamese_nukta_letters_and_bengali_ra_patched() -> None:
    """as_rules spelled out words with ড় ঢ় য় typed as letter + nukta (the NFC
    form), with the one-letter ড় ঢ়, or with the Bengali র; CMakeLists.txt
    patches them all to read like the one-letter forms and ৰ.

    Without the patch "বাড়ি" (house) phonemizes to the names of its letters.
    """
    phonemizer = EspeakPhonemizer()
    nukta = "\u09bc"
    pairs = [
        # বাড়ি, house
        ("\u09ac\u09be\u09a1" + nukta + "\u09bf", "\u09ac\u09be\u09dc\u09bf"),
        # গাঢ়, deep
        ("\u0997\u09be\u09a2" + nukta, "\u0997\u09be\u09dd"),
        # মায়া, affection
        ("\u09ae\u09be\u09af" + nukta + "\u09be", "\u09ae\u09be\u09df\u09be"),
        # আৰু, and, typed with the Bengali র
        ("\u0986\u09b0\u09c1", "\u0986\u09f0\u09c1"),
    ]
    for typed, assamese in pairs:
        (phonemes,) = phonemizer.phonemize("as", assamese)
        assert " " not in phonemes, assamese
        assert phonemizer.phonemize("as", typed) == [phonemes], typed

    (house,) = phonemizer.phonemize("as", pairs[0][0])
    assert "".join(house) == "bˈar.i"


def test_odia_wa_patched() -> None:
    """or_rules had no rule for ୱ (U+0B71), so words with it were spelled out;
    CMakeLists.txt reads it as ଵ (U+0B35)."""
    phonemizer = EspeakPhonemizer()
    # ଦ୍ୱାରା, by
    (by_wa,) = phonemizer.phonemize("or", "\u0b26\u0b4d\u0b71\u0b3e\u0b30\u0b3e")
    (by_va,) = phonemizer.phonemize("or", "\u0b26\u0b4d\u0b35\u0b3e\u0b30\u0b3e")
    assert by_wa == by_va
    assert "".join(by_wa) == "dwˈaɾa"


def test_bengali_nukta_letters_patched() -> None:
    """bn_rules dropped the vowel sign after ড় ঢ় য় typed as letter + nukta (the
    NFC form) and read a word-final one-letter য় as "jo"; CMakeLists.txt reads
    both forms alike, with the vowel and with a final "j"."""
    phonemizer = EspeakPhonemizer()
    nukta = "\u09bc"
    pairs = [
        # দিয়ে, with / having given
        ("\u09a6\u09bf\u09af" + nukta + "\u09c7", "\u09a6\u09bf\u09df\u09c7"),
        # বাড়ি, house
        ("\u09ac\u09be\u09a1" + nukta + "\u09bf", "\u09ac\u09be\u09dc\u09bf"),
        # হয়, is
        ("\u09b9\u09af" + nukta, "\u09b9\u09df"),
    ]
    for typed, bengali in pairs:
        assert phonemizer.phonemize("bn", typed) == phonemizer.phonemize(
            "bn", bengali
        ), typed

    (with_,) = phonemizer.phonemize("bn", pairs[0][0])
    assert "".join(with_) == "dˈie"
    (is_,) = phonemizer.phonemize("bn", pairs[2][1])
    assert "".join(is_) == "hˈɔj"


def test_repeated_short_text_inputs() -> None:
    """Short repeated inputs that overflowed buffers in older espeak-ng (#488)."""
    phonemizer = EspeakPhonemizer()
    inputs = [
        "é." * 60,
        "a." * 100,
        "a1" * 380,
        "$1@a.9é." * 300,
    ]
    for voice in ("en-us", "fr", "de"):
        for text in inputs:
            sentences = phonemizer.phonemize(voice, text)
            assert sentences and any(sentences)
