import numpy as np
import pytest

from fluency import acoustics


def test_finds_silences_and_their_lengths(make_speech):
    wave = make_speech([(0.5, 2.0), (2.4, 4.0), (5.2, 6.0)], 7.0)
    found = acoustics.silences(acoustics.measure(wave), 0.25, start=0.5, end=6.0)
    assert len(found) == 2
    (a0, a1), (b0, b1) = found
    assert a0 == pytest.approx(2.0, abs=0.04) and a1 == pytest.approx(2.4, abs=0.04)
    assert b1 - b0 == pytest.approx(1.2, abs=0.05)


def test_ignores_short_gaps_and_silence_outside_the_window(make_speech):
    wave = make_speech([(0.5, 1.0), (1.15, 2.0)], 3.0)  # a 0.15 s gap, then trailing silence
    assert acoustics.silences(acoustics.measure(wave), 0.25, start=0.5, end=2.0) == []


def test_a_click_does_not_split_a_pause(make_speech):
    wave = make_speech([(0.5, 1.5), (2.5, 3.5)], 4.0)
    wave[int(2.0 * 16000):int(2.02 * 16000)] += 0.5  # 20 ms click in the middle of the pause
    found = acoustics.silences(acoustics.measure(wave), 0.25, start=0.5, end=3.5)
    assert len(found) == 1 and found[0][1] - found[0][0] == pytest.approx(1.0, abs=0.05)


def test_threshold_adapts_to_the_recording_level(make_speech):
    quiet = make_speech([(0.5, 1.5), (2.0, 3.0)], 3.5) * 0.05
    found = acoustics.silences(acoustics.measure(quiet), 0.25, start=0.5, end=3.0)
    assert len(found) == 1


def test_handles_tiny_and_empty_input():
    assert acoustics.silences(acoustics.measure(np.zeros(10, dtype=np.float32)), 0.25) == []
    assert acoustics.silences(acoustics.measure(np.zeros(0, dtype=np.float32)), 0.25) == []
