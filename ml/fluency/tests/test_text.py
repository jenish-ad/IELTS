import pytest

from fluency import text


@pytest.mark.parametrize("word, count", [
    ("Sweden", 2), ("27", 4), ("responsibilities", 6), ("Hello,", 2), ("the", 1), ("well-known", 2),
    ("1st", 1), ("1990", 4), ("2019", 5), ("...", 0), ("blorptastic", 3),
])
def test_syllables(word, count):
    assert text.syllables(word) == count


def test_number_words():
    assert text.number_words(27) == ["twenty", "seven"]
    assert text.number_words(1990) == ["nineteen", "ninety"]
    assert text.number_words(2005) == ["two", "thousand", "five"]
    assert text.number_words(340) == ["three", "hundred", "forty"]


def test_clean_and_clause_end():
    assert text.clean("Hello,") == "hello"
    assert text.clean("don't.") == "don't"
    assert text.ends_clause("city,") and text.ends_clause("there?") and not text.ends_clause("the")
    assert text.is_filler("Uh,") and not text.is_filler("a")


def test_repetitions():
    words = "I I think I think it is is uh is good".split()
    found = text.repetitions(words)
    assert [" ".join(words[a:b]) for a, b in found] == ["I", "I think", "is", "is"]


def test_repetitions_skip_doubles_said_on_purpose():
    assert text.repetitions("I had had enough of it, very very good".split()) == []
