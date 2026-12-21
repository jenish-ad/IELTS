import math

from band.features import CRITERION, DIRECTION, FEATURES, answer_features, mtld, tokens
from band.features import test_features as features_of


def answer(seconds, run=8.0, pron=70.0, vocab=6, text="I really like living in Kathmandu because it is lively"):
    return {
        "seconds": seconds,
        "text": text,
        "fluency": {"features": {"mean_length_of_run": run, "fillers_per_minute": 5.0}},
        "pronunciation": {"scores": {"total": pron, "accuracy": pron, "fluency": pron, "prosodic": pron},
                          "words": [{"unclear": False}, {"unclear": True}]},
        "language": {"vocabulary": {"score": vocab}, "grammar": {"score": 5}},
    }


def test_every_feature_has_a_criterion_and_a_direction():
    assert set(CRITERION) == set(FEATURES) == set(DIRECTION)


def test_tokens_drop_fillers_and_punctuation():
    assert tokens("Um, I don't, uh, KNOW.") == ["i", "don't", "know"]


def test_mtld_needs_fifty_words_and_rewards_variety():
    assert mtld(["word"] * 49) is None
    repetitive = ["the", "cat", "sat"] * 40
    varied = [f"w{i}" for i in range(120)]
    assert mtld(varied) > mtld(repetitive)


def test_answer_features_reads_module_results():
    row = answer_features(answer(20))
    assert row["mean_length_of_run"] == 8.0
    assert row["pron_total"] == 70.0
    assert row["pron_unclear_ratio"] == 0.5
    assert row["vocabulary_score"] == 6.0 and row["grammar_score"] == 5.0
    assert row["pause_ratio"] is None  # not in the fluency result


def test_answer_features_with_nothing_assessed():
    row = answer_features({"seconds": 10, "text": "hello"})
    assert all(v is None for v in row.values())


def test_test_features_weight_by_length_and_skip_short_answers():
    features = features_of([answer(30, run=10), answer(10, run=4), answer(2, run=100)])
    assert math.isclose(features["mean_length_of_run"], (10 * 30 + 4 * 10) / 40)


def test_test_features_fall_back_to_short_answers_when_all_are_short():
    features = features_of([answer(3, run=5)])
    assert features["mean_length_of_run"] == 5


def test_test_features_cover_every_feature():
    features = features_of([answer(20, text="wonderful " * 10 + " ".join(f"w{i}" for i in range(60)))])
    assert set(features) == set(FEATURES)
    assert features["mtld"] is not None
    assert 0 < features["long_word_ratio"] < 1
