import csv

import pytest

from grammar_vocab import predictor
from grammar_vocab.training import read_dataset, train


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "phoneme_error_rate", "grammar_score", "vocabulary_score", "band_score",
        ])
        writer.writeheader()
        writer.writerows(rows)


def test_training_rejects_small_or_out_of_range_data(tmp_path):
    input_path = tmp_path / "scores.csv"
    write_rows(input_path, [{"phoneme_error_rate": 0.1, "grammar_score": 6, "vocabulary_score": 6, "band_score": 6}])
    with pytest.raises(ValueError, match="At least 10"):
        read_dataset(input_path)

    rows = [{"phoneme_error_rate": 0.1, "grammar_score": 6, "vocabulary_score": 6, "band_score": 6}
            for _ in range(10)]
    rows[0]["grammar_score"] = 10
    write_rows(input_path, rows)
    with pytest.raises(ValueError, match="between 0 and 9"):
        read_dataset(input_path)


def test_trained_model_can_be_loaded_and_used(tmp_path):
    pytest.importorskip("xgboost", reason="install the training extra to exercise XGBoost inference")
    input_path = tmp_path / "scores.csv"
    rows = [
        {
            "phoneme_error_rate": i / 20,
            "grammar_score": 4 + i / 2,
            "vocabulary_score": 4.5 + i / 2,
            "band_score": 4 + i / 2,
        }
        for i in range(12)
    ]
    write_rows(input_path, rows)
    model_path = tmp_path / "band-model.json"
    try:
        assert train(input_path, model_path) >= 0
        predictor.load_models(model_path=model_path)
        assert predictor.models_loaded()
        prediction = predictor.predict_band_score(0.1, 6, 6.5)
        assert prediction is not None
        assert 0 <= prediction <= 9
        assert prediction * 2 == round(prediction * 2)
    finally:
        predictor.load_models(model_path=tmp_path / "missing-model.json")
