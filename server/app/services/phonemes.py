"""Thin adapter between the API and the ``phonemes`` ML module."""

import logging
import os
import threading

import numpy as np

from app.config import get_settings

# The module picks its recognizer and weights from the environment when it is first imported.
os.environ.update(get_settings().phonemes_environment())

import phonemes  # noqa: E402

from app.schemas.parakeet import Transcript
from app.schemas.phonemes import PhonemeAnalysis

logger = logging.getLogger(__name__)

# One analysis at a time: the models are shared and the work is CPU/GPU bound.
_lock = threading.Lock()


def load(device: str) -> None:
    env = get_settings().phonemes_environment()
    if "PHONEMES_PHONE_MODEL" in env and "PHONEMES_WEIGHTS_DIR" not in env:
        logger.warning("PHONEMES_PHONE_MODEL is set without PHONEMES_WEIGHTS_DIR: the shipped word model and "
                       "scorers were trained on the original recognizer, scores may be off")
    logger.info("phone recognizer: %s, weights: %s", env.get("PHONEMES_PHONE_MODEL", "original"),
                env.get("PHONEMES_WEIGHTS_DIR", "shipped"))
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
