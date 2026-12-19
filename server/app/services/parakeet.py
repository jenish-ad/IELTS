"""Thin adapter between the API and the ``parakeet`` ML module."""

import threading

import numpy as np
import parakeet

from app.schemas.parakeet import Transcript

# One transcription at a time: the model is shared and the work is CPU/GPU bound.
_lock = threading.Lock()


def load(device: str) -> None:
    parakeet.load_models(device=device)


def is_ready() -> bool:
    return parakeet.models_loaded()


def transcribe(waveform: np.ndarray) -> Transcript:
    with _lock:
        result = parakeet.analyze(waveform)
    return Transcript.model_validate(result)
