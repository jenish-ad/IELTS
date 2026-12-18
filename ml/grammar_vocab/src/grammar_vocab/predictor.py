"""Load and run the optional XGBoost overall-band model."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

_MODEL_PATH = Path(__file__).parent / "weights" / "overall_band.json"
_model: XGBRegressor | None = None
_lock = threading.Lock()


def load_models(device: str | None = None, model_path: str | Path | None = None) -> None:
    """Load the trained XGBoost model if its artifact exists."""
    global _model
    path = Path(model_path) if model_path else _MODEL_PATH
    if not path.is_file():
        with _lock:
            _model = None
        logger.info("XGBoost band model not found at %s; band predictions are disabled", path)
        return

    try:
        from xgboost import XGBRegressor
    except ImportError as error:
        raise RuntimeError("The XGBoost band model requires the 'training' extra.") from error

    model = XGBRegressor()
    model.load_model(path)
    with _lock:
        _model = model


def models_loaded() -> bool:
    """Whether a trained XGBoost band model is available for predictions."""
    return _model is not None


def predict_band_score(
    pronunciation_error_rate: float,
    grammar_score: float,
    vocabulary_score: float,
) -> float | None:
    """Predict and round an IELTS Speaking band, or return ``None`` without a trained model."""
    with _lock:
        model = _model
        if model is None:
            return None
        features = np.array([[pronunciation_error_rate, grammar_score, vocabulary_score]], dtype=np.float32)
        prediction = float(model.predict(features)[0])
    return round(min(9.0, max(0.0, prediction)) * 2) / 2
