"""Silent pauses, found in the waveform itself.

Parakeet's word timestamps cannot be used for pauses: its word ends run into the next word, so most
silences between words come out as 0 s. This module measures the energy of the audio every 10 ms
instead, and calls a frame silent when it is quieter than a threshold set from the recording's own
noise floor and speech level, so it adapts to the microphone and the room.

Everything is numpy; nothing to load.
"""

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
HOP = 160  # 10 ms
WINDOW = 400  # 25 ms
FRAME_SECONDS = HOP / SAMPLE_RATE

#: Silence threshold: at least this many dB over the noise floor ...
MIN_SILENCE_MARGIN_DB = 6.0
#: ... and this fraction of the way from the noise floor to the speech level.
SILENCE_FRACTION = 0.3
#: Noise floor and speech level: these percentiles of the frame energies.
FLOOR_PERCENTILE, SPEECH_PERCENTILE = 10, 95
#: Sound shorter than this inside silence (a click, a breath) does not end the silence, and silence
#: this short inside speech (a stop consonant's closure) is not silence.
MIN_BLIP_SECONDS = 0.05


@dataclass(frozen=True)
class Frames:
    """Per-frame energy and silence of a recording, one entry every 10 ms."""

    db: np.ndarray
    silent: np.ndarray
    threshold_db: float


def _frame(waveform: np.ndarray) -> np.ndarray:
    padded = np.pad(waveform, (0, max(0, WINDOW - len(waveform))))
    count = 1 + (len(padded) - WINDOW) // HOP
    index = np.arange(WINDOW)[None, :] + HOP * np.arange(count)[:, None]
    return padded[index]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` frame index pairs (end exclusive) of the True runs in ``mask``."""
    if not len(mask):
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _fill_short(mask: np.ndarray, value: bool, max_frames: int) -> np.ndarray:
    """Flip runs of ``value`` no longer than ``max_frames`` that have other frames on both sides."""
    out = mask.copy()
    for start, end in runs(mask == value):
        if end - start <= max_frames and start > 0 and end < len(mask):
            out[start:end] = not value
    return out


def measure(waveform: np.ndarray) -> Frames:
    """Energy (dB) and silence of a 16 kHz mono waveform, every 10 ms."""
    waveform = np.asarray(waveform, dtype=np.float64)
    if len(waveform):
        waveform = waveform - waveform.mean()
    frames = _frame(waveform)
    db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-10)

    floor, speech = np.percentile(db, FLOOR_PERCENTILE), np.percentile(db, SPEECH_PERCENTILE)
    threshold = floor + max(MIN_SILENCE_MARGIN_DB, SILENCE_FRACTION * (speech - floor))
    silent = db < threshold
    blip = round(MIN_BLIP_SECONDS / FRAME_SECONDS)
    silent = _fill_short(silent, False, blip)
    silent = _fill_short(silent, True, blip)
    return Frames(db=db, silent=silent, threshold_db=float(threshold))


def silences(frames: Frames, min_seconds: float, start: float = 0.0,
             end: float | None = None) -> list[tuple[float, float]]:
    """``(start, end)`` seconds of every silence of at least ``min_seconds`` that lies wholly inside ``[start, end]``."""
    end = len(frames.silent) * FRAME_SECONDS if end is None else end
    out = []
    for a, b in runs(frames.silent):
        t0, t1 = a * FRAME_SECONDS, b * FRAME_SECONDS
        if t0 >= start - 1e-9 and t1 <= end + 1e-9 and t1 - t0 >= min_seconds - 1e-9:
            out.append((round(t0, 3), round(t1, 3)))
    return out
