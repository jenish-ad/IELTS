import json

import numpy as np
import pytest

import fluency


def parakeet_like(spans_and_words):
    """Words timed like Parakeet: each word ends where the next starts, hiding the pauses."""
    words = [{"word": w, "start": s, "end": e, "confidence": 0.9} for (s, e), w in spans_and_words]
    for a, b in zip(words, words[1:]):
        a["end"] = b["start"]
    return words


SPEECH = [
    ((0.50, 0.80), "I"), ((0.80, 1.20), "live"), ((1.20, 1.50), "in"), ((1.50, 2.00), "Kathmandu."),
    # 0.6 s pause at a sentence end
    ((2.60, 2.90), "It"), ((2.90, 3.10), "is"), ((3.10, 3.40), "a"),
    # 1.2 s pause in the middle of a clause, after "a"
    ((4.60, 5.00), "very"), ((5.00, 5.40), "busy"), ((5.40, 5.70), "uh"), ((5.70, 6.20), "city"),
    ((6.20, 6.50), "city."),
]


@pytest.fixture
def answer(make_speech):
    spans = [(s, e) for (s, e), _ in SPEECH]
    return make_speech(spans, 7.0), parakeet_like(SPEECH)


def test_finds_pauses_the_word_timestamps_hide(answer):
    wave, words = answer
    assert all(a["end"] == b["start"] for a, b in zip(words, words[1:]))
    result = fluency.analyze(wave, words)
    pauses = result["pauses"]
    assert [p["kind"] for p in pauses] == ["boundary", "mid_clause"]
    assert [p["after"] for p in pauses] == ["Kathmandu.", "a"]
    assert pauses[0]["duration"] == pytest.approx(0.6, abs=0.05)
    assert pauses[1]["duration"] == pytest.approx(1.2, abs=0.05) and pauses[1]["long"]


def test_features_and_score(answer):
    wave, words = answer
    result = fluency.analyze(wave, words)
    f = result["features"]
    assert f["word_count"] == 11  # the filler is not a word
    assert result["fillers"] == [{"word": "uh", "start": 5.4}]
    assert f["mid_clause_pauses_per_minute"] == pytest.approx(60 / 6.0, rel=0.02)
    assert f["long_pauses_per_minute"] == pytest.approx(60 / 6.0, rel=0.02)
    assert f["pause_ratio"] == pytest.approx(1.8 / 6.0, abs=0.02)
    assert f["repetitions_per_100_words"] == pytest.approx(100 / 11, abs=0.01)
    assert result["repetitions"][0]["text"] == "city"
    # runs: "I live in Kathmandu" | "It is a" | "very busy" | "city city" (pauses and the filler end runs)
    assert f["mean_length_of_run"] == pytest.approx(f["syllable_count"] / 4)
    assert f["part2_coverage"] is None
    assert 0 <= result["score"] <= 1
    assert set(result["subscores"]) == set(fluency.scoring.FEATURES)
    assert not result["reliable"]  # 6 seconds, 11 words
    json.dumps(result)


def test_part2_adds_coverage(answer):
    wave, words = answer
    result = fluency.analyze(wave, words, part=2)
    assert result["features"]["part2_coverage"] == pytest.approx(6.0 / 120, abs=0.001)
    assert result["subscores"]["part2_coverage"] == 0.0


def test_no_speech():
    result = fluency.analyze(np.zeros(16000, dtype=np.float32), [{"word": "um", "start": 0.1, "end": 0.3}])
    assert result["score"] is None and result["pauses"] == [] and result["warnings"]


def test_skips_words_without_usable_times(answer):
    wave, words = answer
    broken = words + [{"word": "x", "start": None, "end": 1.0}, {"word": "y"}, {"word": "z", "start": 3, "end": 2}]
    assert fluency.analyze(wave, broken)["features"] == fluency.analyze(wave, words)["features"]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        fluency.analyze(np.zeros((2, 100), dtype=np.float32), [])
    with pytest.raises(ValueError):
        fluency.analyze(np.zeros(100, dtype=np.float32), [], part=4)
