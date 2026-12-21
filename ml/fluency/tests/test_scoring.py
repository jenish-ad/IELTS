import pytest

from fluency import scoring


def test_subscore_is_linear_and_clamped_either_way():
    assert scoring.subscore(7.5, 3.0, 12.0) == 0.5
    assert scoring.subscore(1.0, 3.0, 12.0) == 0.0
    assert scoring.subscore(20.0, 3.0, 12.0) == 1.0
    assert scoring.subscore(9.0, 15.0, 3.0) == 0.5  # lower is better
    assert scoring.subscore(1.0, 15.0, 3.0) == 1.0


@pytest.mark.parametrize("part", [None, 1, 2, 3])
def test_weights_add_up_to_one(part):
    assert sum(scoring.weights(part).values()) == pytest.approx(1.0)
    assert (scoring.PART2_FEATURE in scoring.weights(part)) == (part == 2)


def best_features():
    return {name: one_at for name, (_, one_at, _) in scoring.FEATURES.items()}


def test_score_runs_from_zero_to_one():
    assert scoring.score(best_features())[0] == 1.0
    worst = {name: zero_at for name, (zero_at, _, _) in scoring.FEATURES.items()}
    assert scoring.score(worst)[0] == 0.0


def test_missing_features_are_left_out():
    features = best_features()
    features["pause_ratio"] = None
    score, subs = scoring.score(features)
    assert score == 1.0 and "pause_ratio" not in subs
    assert scoring.score({}) == (None, {})


def test_part2_coverage_counts_only_in_part2():
    features = best_features() | {scoring.PART2_FEATURE: 0.4}
    assert scoring.score(features, part=1)[0] == 1.0
    assert scoring.score(features, part=2)[0] == pytest.approx(1 - scoring.PART2_WEIGHT)
