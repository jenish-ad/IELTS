import os
from dataclasses import dataclass
from unittest import mock

import numpy as np
import pytest

import parakeet
from parakeet import api

ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "developer1.flac")


@dataclass
class FakeResult:
    text: str
    tokens: list
    timestamps: list
    end_timestamps: list
    logprobs: list


class FakeModel:
    """Says "hello there" in every piece it is given, and remembers the piece lengths."""

    def __init__(self):
        self.lengths = []

    def recognize(self, waveform, sample_rate):
        self.lengths.append(len(waveform))
        return FakeResult("Hello there.", [" Hello", " there", "."], [0.1, 0.5, 0.8], [0.4, 0.8, 0.88],
                          [-0.1, -0.2, -0.05])


@pytest.fixture
def fake_model():
    model = FakeModel()
    with mock.patch.object(api, "_model", model), mock.patch.object(api, "_model_name", "fake"):
        yield model


def test_short_recording(fake_model):
    result = parakeet.analyze(np.zeros(3 * 16000, dtype=np.float32))
    assert result["text"] == "Hello there."
    assert [w["word"] for w in result["words"]] == ["Hello", "there."]
    assert result["duration"] == 3.0
    assert result["model"] == "fake"
    assert fake_model.lengths == [3 * 16000]


def test_long_recording_is_transcribed_in_pieces_on_one_timeline(fake_model):
    result = parakeet.analyze(np.zeros(60 * 16000, dtype=np.float32))
    assert len(fake_model.lengths) > 1
    assert sum(fake_model.lengths) == 60 * 16000
    assert result["text"] == " ".join(["Hello there."] * len(fake_model.lengths))
    starts = [w["start"] for w in result["words"]]
    assert starts == sorted(starts)
    assert starts[-1] > 25


def test_rejects_stereo(fake_model):
    with pytest.raises(ValueError):
        parakeet.analyze(np.zeros((2, 16000), dtype=np.float32))


def test_providers_fall_back_to_cpu():
    with mock.patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
        assert api._providers("cuda") == ["CPUExecutionProvider"]
        assert api._providers("auto") == ["CPUExecutionProvider"]


def test_providers_use_cuda_when_available():
    available = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    with mock.patch("onnxruntime.get_available_providers", return_value=available):
        assert api._providers("cuda:1")[0] == ("CUDAExecutionProvider", {"device_id": 1})
        assert api._providers("cpu") == ["CPUExecutionProvider"]


@pytest.mark.skipif(not os.environ.get("PARAKEET_MODEL_TESTS"),
                    reason="downloads the model (about 2.5 GB): set PARAKEET_MODEL_TESTS=1")
def test_real_model():
    import subprocess

    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", ASSET, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    result = parakeet.analyze(np.frombuffer(pcm, dtype=np.float32))
    assert result["text"] == "Hello, I am a developer."
    assert [w["word"] for w in result["words"]] == ["Hello,", "I", "am", "a", "developer."]
    assert all(0 <= w["confidence"] <= 1 for w in result["words"])
