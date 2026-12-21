"""Thin adapter between the API and the ``band`` ML module."""

import logging

import band

from app.schemas.band import BandAnswer, BandResult

logger = logging.getLogger(__name__)


class NotTrainedError(RuntimeError):
    """The band model has not been trained (no ml/band/src/band/weights/model.json)."""


def load(device: str) -> None:
    try:
        band.load_models(device=device)
    except FileNotFoundError:
        logger.warning("no band model: run ml/band/training/train.py; /api/band/predict answers 503 until then")


def is_ready() -> bool:
    return band.models_loaded()


def predict(answers: list[BandAnswer]) -> BandResult:
    """No lock: a few hundred shallow trees on one row."""
    try:
        result = band.analyze([a.model_dump() for a in answers])
    except FileNotFoundError as e:
        raise NotTrainedError(str(e)) from e
    return BandResult.model_validate(result)
