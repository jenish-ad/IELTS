import json

import numpy as np
import pytest
import xgboost as xgb

import band
from band import api
from band.features import FEATURES


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    """A model trained on synthetic data where the band follows the vocabulary score."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, len(FEATURES))).astype(np.float32)
    vocab = FEATURES.index("vocabulary_score")
    x[:, vocab] = rng.uniform(3, 9, 60)
    y = 4 + 0.5 * x[:, vocab]
    booster = xgb.train({"max_depth": 2, "eta": 0.3}, xgb.DMatrix(x, label=y, feature_names=list(FEATURES)), 50)
    booster.save_model(str(tmp_path / "model.json"))
    (tmp_path / "meta.json").write_text(json.dumps({"features": list(FEATURES), "band_range": [5.5, 8.5],
                                                    "candidates": 60}))
    monkeypatch.setattr(api, "_booster", None)
    band.load_models(weights_dir=tmp_path)
    yield
    monkeypatch.setattr(api, "_booster", None)


def answer(vocab, seconds=40.0):
    return {"seconds": seconds, "text": "I like it",
            "language": {"vocabulary": {"score": vocab}, "grammar": {"score": vocab}}}


@pytest.mark.parametrize("value, expected", [(6.2, 6.0), (6.25, 6.5), (6.74, 6.5), (6.75, 7.0), (7.0, 7.0)])
def test_round_band_to_half_bands(value, expected):
    assert band.round_band(value) == expected


def test_load_models_without_weights_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_booster", None)
    with pytest.raises(FileNotFoundError):
        band.load_models(weights_dir=tmp_path)


def test_analyze_result_shape(tiny_model):
    result = band.analyze([answer(8), answer(8), answer(8)])
    assert result["band"] == band.round_band(result["band_raw"])
    assert set(result["criteria"]) <= {"fluency", "pronunciation", "vocabulary", "grammar"}
    assert set(result["contributions"]) == set(FEATURES)
    # SHAP values add up to the prediction.
    assert abs(result["baseline"] + sum(result["contributions"].values()) - result["band_raw"]) < 0.01
    json.dumps(result)


def test_analyze_follows_the_model(tiny_model):
    assert band.analyze([answer(8)] * 3)["band_raw"] > band.analyze([answer(4)] * 3)["band_raw"]


def test_missing_criteria_are_flagged(tiny_model):
    result = band.analyze([answer(7)] * 3)
    assert not result["reliable"]
    assert any("pronunciation" in w for w in result["warnings"])


def test_short_tests_are_unreliable_without_a_warning(tiny_model):
    result = band.analyze([answer(7, seconds=10)])
    assert not result["reliable"]
    assert not any("s of speech" in w for w in result["warnings"])


def test_analyze_needs_answers():
    with pytest.raises(ValueError):
        band.analyze([])
