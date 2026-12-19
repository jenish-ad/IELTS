import math

import pytest
from parakeet.words import group_words

# What Parakeet returned for tests/assets/developer1.flac
TOKENS = [" He", "ll", "o", ",", " I", " am", " a", " de", "vel", "op", "er", "."]
STARTS = [0.64, 0.96, 1.2, 1.36, 1.52, 1.68, 1.84, 2.08, 2.24, 2.32, 2.64, 2.8]
ENDS = [0.96, 1.2, 1.36, 1.52, 1.68, 1.84, 2.08, 2.16, 2.32, 2.48, 2.72, 2.88]


def test_pieces_make_words_with_their_punctuation():
    words = group_words(TOKENS, STARTS, ENDS)
    assert [w["word"] for w in words] == ["Hello,", "I", "am", "a", "developer."]
    assert words[0]["start"] == 0.64 and words[0]["end"] == 1.52
    assert words[-1]["start"] == 2.08 and words[-1]["end"] == 2.88
    assert all(w["confidence"] is None for w in words)


def test_offset_moves_the_words_to_the_recording():
    words = group_words(TOKENS, STARTS, ENDS, offset=20.0)
    assert words[0]["start"] == pytest.approx(20.64)
    assert words[-1]["end"] == pytest.approx(22.88)


def test_without_end_timestamps_a_token_lasts_until_the_next():
    words = group_words([" Hi", " there"], [0.0, 0.4])
    assert words[0]["end"] == 0.4
    assert words[1]["end"] == pytest.approx(0.48)


def test_confidence_is_the_geometric_mean_of_the_pieces():
    words = group_words([" He", "llo"], [0.0, 0.08], [0.08, 0.16], [math.log(0.9), math.log(0.4)])
    assert words[0]["confidence"] == pytest.approx(0.6)


def test_a_first_piece_without_space_starts_a_word():
    assert [w["word"] for w in group_words(["Yes", "."], [0.0, 0.08])] == ["Yes."]


def test_lone_punctuation_is_dropped():
    assert group_words([".", " ok"], [0.0, 0.1]) == [
        {"word": "ok", "start": 0.1, "end": pytest.approx(0.18), "confidence": None}]


def test_nothing_heard():
    assert group_words([], []) == []
