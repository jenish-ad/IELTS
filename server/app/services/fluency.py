"""Thin adapter between the API and the ``fluency`` ML module."""

import fluency
import numpy as np

from app.schemas.fluency import FluencyAnalysis
from app.schemas.parakeet import Transcript


def load(device: str) -> None:
    fluency.load_models(device=device)


def is_ready() -> bool:
    return fluency.models_loaded()


def analyze(waveform: np.ndarray, transcript: Transcript, part: int | None = None) -> FluencyAnalysis:
    """No lock: signal processing and a dictionary lookup, quick and thread-safe."""
    result = fluency.analyze(waveform, [w.model_dump() for w in transcript.words], part=part)
    result["features"] = result["features"] or None
    return FluencyAnalysis.model_validate({**result, "transcript": transcript})
