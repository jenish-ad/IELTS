import io
import os
import shutil

import numpy as np
import pytest
import soundfile as sf

os.environ["PRELOAD_MODELS"] = "false"  # the API tests never load a model

from app.config import Settings, get_settings
from app.main import create_app
from fastapi.testclient import TestClient

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def wav_bytes(seconds=1.0, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV")
    return buffer.getvalue()


SCORES = {"total": 74.0, "accuracy": 80.7, "fluency": 78.8, "prosodic": 76.7}
QUALITY = {"duration": 1.0, "level_db": -13.5, "clipping_ratio": 0.0, "snr_db": 3.1, "issues": []}


def read_result(text="hello world"):
    """What phonemes.analyze returns for a read sentence."""
    return {
        "mode": "read", "expected_text": text, "score": 74.0, "scores": SCORES, "transcribe": "HELLO WORLD",
        "language": "en", "duration": 1.0,
        "words": [
            {"word": "hello", "position": 0, "start": 0.1, "end": 0.4, "expected": "həloʊ", "heard": "həloʊ",
             "confidence": 0.02, "mispronounced": False, "unclear": False, "missing": False, "guessed": False,
             "phones": [{"expected": "h", "heard": "h", "confidence": 0.01, "start": 0.1, "end": 0.15}]},
            {"word": "world", "position": 1, "start": 0.5, "end": 0.9, "expected": "wɚld", "heard": "wɔl",
             "confidence": 0.81, "mispronounced": True, "unclear": False, "missing": False, "guessed": False,
             "phones": [{"expected": "ɚ", "heard": "ɔ", "confidence": 0.9, "start": 0.6, "end": 0.7}]},
        ],
        "words_with_errors": ["world"], "unclear_words": [], "extra": [],
        "alignment": {"reliable": True, "sentence_probability": 0.97, "log_likelihood_per_phone": -0.3,
                      "plausible_phone_ratio": 0.9},
        "phoneme_error_rate": 0.25, "word_error_rate": 0.0, "segments": [], "speech_duration": None,
        "audio_quality": QUALITY, "reliable": True, "reasons": [],
    }


def free_result():
    """What phonemes.analyze returns for free speech."""
    return {
        "mode": "free", "expected_text": None, "score": 70.7, "scores": SCORES, "transcribe": "hello world",
        "language": "en", "duration": 1.0,
        "words": [{"word": "hello", "position": 0, "start": 0.1, "end": 0.4, "expected": "həloʊ", "heard": "hɛlo",
                   "confidence": 0.7, "mispronounced": False, "unclear": True, "missing": False, "guessed": False,
                   "phones": []}],
        "words_with_errors": [], "unclear_words": ["hello"], "extra": [], "alignment": None,
        "phoneme_error_rate": None, "word_error_rate": None,
        "segments": [{"start": 0.0, "end": 1.0, "transcribe": "hello world", "scores": SCORES}],
        "speech_duration": 1.0, "audio_quality": QUALITY, "reliable": False,
        "reasons": ["less than 3 s of speech", "fewer than 4 words recognized"],
    }


def transcript():
    """What parakeet.analyze returns."""
    return {
        "text": "Hello, world.",
        "words": [{"word": "Hello,", "start": 0.08, "end": 0.48, "confidence": 0.97},
                  {"word": "world.", "start": 0.56, "end": 0.96, "confidence": 0.91}],
        "duration": 1.0,
        "model": "nemo-parakeet-tdt-0.6b-v2",
    }


@pytest.fixture
def settings():
    return Settings(_env_file=None, preload_models=False)


@pytest.fixture
def client(settings):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
