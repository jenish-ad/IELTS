"""Fit the overall IELTS Speaking band model from expert-labelled feature rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from xgboost import XGBRegressor

FEATURES = ["phoneme_error_rate", "grammar_score", "vocabulary_score"]
TARGET = "band_score"
DEFAULT_OUTPUT = Path(__file__).parent / "weights" / "overall_band.json"


def read_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = set(FEATURES + [TARGET])
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must include these columns: {', '.join(FEATURES + [TARGET])}")
        rows = list(reader)

    if len(rows) < 10:
        raise ValueError("At least 10 complete, human-labelled rows are required.")
    try:
        values = np.array([[float(row[column]) for column in FEATURES + [TARGET]] for row in rows], dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Every feature and band_score must be a finite number.") from error

    if not np.isfinite(values).all():
        raise ValueError("Every feature and band_score must be a finite number.")
    if (values[:, 0] < 0).any():
        raise ValueError("phoneme_error_rate must be non-negative.")
    if ((values[:, 1:3] < 0) | (values[:, 1:3] > 9)).any():
        raise ValueError("grammar_score and vocabulary_score must be between 0 and 9.")
    if ((values[:, 3] < 0) | (values[:, 3] > 9)).any():
        raise ValueError("band_score must be between 0 and 9.")
    return values[:, :3], values[:, 3]


def new_model() -> XGBRegressor:
    from xgboost import XGBRegressor

    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=1,
    )


def train(input_path: Path, output_path: Path) -> float:
    features, labels = read_dataset(input_path)
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(labels))
    test_size = max(2, int(round(len(indices) * 0.2)))
    test_indices, train_indices = indices[:test_size], indices[test_size:]
    if len(train_indices) < 2:
        raise ValueError("At least 10 rows are required to leave enough data for training and evaluation.")

    evaluation_model = new_model()
    evaluation_model.fit(features[train_indices], labels[train_indices])
    predictions = evaluation_model.predict(features[test_indices])
    mae = float(np.mean(np.abs(predictions - labels[test_indices])))
    model = new_model()
    model.fit(features, labels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(output_path)
    return mae


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV of expert-labelled assessment scores")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="path for the XGBoost JSON model")
    args = parser.parse_args()
    mae = train(args.input, args.output)
    print(json.dumps({"model": str(args.output), "holdout_mae": round(mae, 3)}, indent=2))
