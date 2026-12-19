import numpy as np
from parakeet.chunks import SAMPLE_RATE, split_points


def noise(seconds, level=0.3, seed=0):
    return (level * np.random.default_rng(seed).standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)


def test_short_recording_is_one_piece():
    waveform = noise(10)
    assert split_points(waveform) == [0, len(waveform)]


def test_exactly_the_limit_is_one_piece():
    waveform = noise(25)
    assert split_points(waveform) == [0, len(waveform)]


def test_long_recording_is_cut_at_its_pause():
    waveform = noise(40)
    pause = slice(18 * SAMPLE_RATE, int(18.5 * SAMPLE_RATE))
    waveform[pause] = 0.0
    points = split_points(waveform)
    assert len(points) == 3
    assert 18 * SAMPLE_RATE <= points[1] <= 18.5 * SAMPLE_RATE


def test_every_piece_is_within_bounds():
    waveform = noise(180)
    points = split_points(waveform)
    lengths = np.diff(points) / SAMPLE_RATE
    assert points[0] == 0 and points[-1] == len(waveform)
    assert all(length <= 25 for length in lengths)
    assert all(length >= 12 for length in lengths[:-1])


def test_empty_waveform():
    assert split_points(np.zeros(0, dtype=np.float32)) == [0, 0]
