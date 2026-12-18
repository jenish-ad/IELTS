"""Thin adapter between the API and the ``phonemes`` ML module."""

import threading

import numpy as np
import phonemes

from app.schemas.phonemes import PhonemeAnalysis

# One analysis at a time: the models are shared and the work is CPU/GPU bound.
_lock = threading.Lock()


def load(device: str) -> None:
    phonemes.load_models(device=device)


def is_ready() -> bool:
    return phonemes.models_loaded()


def analyze(waveform: np.ndarray, expected_text: str | None) -> PhonemeAnalysis:
    with _lock:
        result = phonemes.analyze(waveform, expected_text)
    return PhonemeAnalysis.model_validate(result)
