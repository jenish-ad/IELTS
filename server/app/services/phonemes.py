"""Thin adapter between the API and the ``phonemes`` ML module."""

import threading

import numpy as np
import phonemes

from app.schemas.parakeet import Transcript
from app.schemas.phonemes import PhonemeAnalysis

# One analysis at a time: the models are shared and the work is CPU/GPU bound.
_lock = threading.Lock()


def load(device: str) -> None:
    # The transcript comes from Parakeet: the Wav2Vec2 word recognizer is never needed.
    phonemes.load_models(device=device, transcription=False)


def is_ready() -> bool:
    return phonemes.models_loaded()


def analyze(waveform: np.ndarray, expected_text: str | None, transcript: Transcript) -> PhonemeAnalysis:
    """Score ``waveform`` against Parakeet's ``transcript``, which the result carries along."""
    given = {"text": transcript.text, "words": [word.model_dump() for word in transcript.words]}
    with _lock:
        result = phonemes.analyze(waveform, expected_text, transcript=given)
    return PhonemeAnalysis.model_validate({**result, "transcript": transcript})
