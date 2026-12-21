import numpy as np
import pytest

SAMPLE_RATE = 16000


def speech_like(spans, total_seconds, seed=0):
    """A waveform with a 150 Hz buzz (plus harmonics) over each ``(start, end)`` span and faint noise elsewhere."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(total_seconds * SAMPLE_RATE)) / SAMPLE_RATE
    wave = 0.001 * rng.standard_normal(len(t))
    for start, end in spans:
        on = (t >= start) & (t < end)
        wave[on] += 0.3 * sum(np.sin(2 * np.pi * 150 * k * t[on]) / k for k in range(1, 6))
    return wave.astype(np.float32)


@pytest.fixture
def make_speech():
    return speech_like
