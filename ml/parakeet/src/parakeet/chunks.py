"""Cut a long recording into pieces Parakeet transcribes well.

Parakeet is trained on short utterances: on a 2-minute recording in one pass it gets slow and its
transcript falls apart. Up to :data:`MAX_SECONDS` the recording goes in whole; beyond, it is cut
every :data:`MIN_SECONDS` to :data:`MAX_SECONDS` at its quietest 100 ms, a pause between words in
practice, so that no word is split. A voice activity detector was tried instead: it cut at every
short pause and dropped quiet words, and the short pieces lost their context.
"""

import numpy as np

SAMPLE_RATE = 16000
#: A recording up to this long is transcribed in one pass; no piece is longer.
MAX_SECONDS = 25.0
#: No piece but the last is shorter: the cut is searched between this and MAX_SECONDS.
MIN_SECONDS = 12.0
#: Length of the frames whose energy is compared to find a pause.
FRAME_SECONDS = 0.1


def split_points(waveform, sample_rate=SAMPLE_RATE, max_seconds=MAX_SECONDS, min_seconds=MIN_SECONDS,
                 frame_seconds=FRAME_SECONDS):
    """Sample indices ``[0, cut_1, ..., len(waveform)]``: piece ``i`` is ``waveform[points[i]:points[i + 1]]``."""
    n = len(waveform)
    max_len, min_len = int(max_seconds * sample_rate), int(min_seconds * sample_rate)
    frame = max(1, int(frame_seconds * sample_rate))
    points = [0]
    while n - points[-1] > max_len:
        start = points[-1] + min_len
        window = np.asarray(waveform[start:points[-1] + max_len], dtype=np.float32)
        frames = len(window) // frame
        energy = (window[:frames * frame].reshape(frames, frame) ** 2).mean(axis=1)
        points.append(start + int(np.argmin(energy)) * frame + frame // 2)
    points.append(n)
    return points
