"""Raw fluency features -> 0-1 sub-scores -> one weighted 0-1 score.

Each feature has two anchors: the value that scores 0 and the value that scores 1. In between the
sub-score is linear; beyond, it is clamped. Fixed anchors, rather than scaling over a dataset, keep a
recording's score the same whatever else is scored. The anchors started from second-language fluency
research and were adjusted on band-labelled IELTS answers (``training/calibrate.py``); the weights follow
how closely each feature tracked the band.
"""

#: name: (value scoring 0, value scoring 1, weight). The weights add up to 1.
#: Anchors and weights were checked against 73 band-labelled IELTS candidates (1,027 answers of 8 s or more,
#: Spearman correlation with the band in brackets); see the README.
FEATURES: dict[str, tuple[float, float, float]] = {
    "mean_length_of_run": (4.0, 12.0, 0.25),  # syllables between pauses and fillers (0.54)
    "repetitions_per_100_words": (3.0, 0.0, 0.15),  # (-0.50)
    "articulation_rate": (3.0, 5.0, 0.15),  # syllables per second of speaking (0.32)
    "mid_clause_pauses_per_minute": (15.0, 3.0, 0.15),  # (-0.29)
    "pause_ratio": (0.25, 0.10, 0.10),  # silent time / answer time (-0.41)
    "long_pauses_per_minute": (2.0, 0.0, 0.10),  # silences of 1 s or more (-0.36)
    "fillers_per_minute": (15.0, 4.0, 0.10),  # "um", "uh", as written by the transcriber (-0.31)
}

#: Part 2 (the long turn) only: the share of the two minutes the candidate kept talking. Weighs little:
#: in the calibration answers it barely followed the band (0.18), as some videos cut the long turn short.
PART2_FEATURE = "part2_coverage"
PART2_ANCHORS = (0.4, 0.9)
PART2_WEIGHT = 0.05


def subscore(value: float, zero_at: float, one_at: float) -> float:
    """``value`` mapped linearly from ``zero_at`` (0) to ``one_at`` (1), clamped; either anchor may be the larger."""
    s = (value - zero_at) / (one_at - zero_at)
    return round(min(1.0, max(0.0, s)), 4)


def weights(part: int | None = None) -> dict[str, float]:
    """The weight of every feature; for Part 2 the coverage takes ``PART2_WEIGHT`` and the rest shrink to fit."""
    out = {name: w for name, (_, _, w) in FEATURES.items()}
    if part == 2:
        out = {name: w * (1 - PART2_WEIGHT) for name, w in out.items()}
        out[PART2_FEATURE] = PART2_WEIGHT
    return out


def score(features: dict[str, float | None], part: int | None = None) -> tuple[float | None, dict[str, float]]:
    """``(score, subscores)``: the 0-1 score and the sub-score of every feature that has a value.

    A feature without a value (``None``) is left out and the other weights are scaled up to add to 1.
    """
    subs = {}
    for name, (zero_at, one_at, _) in FEATURES.items():
        if features.get(name) is not None:
            subs[name] = subscore(features[name], zero_at, one_at)
    if part == 2 and features.get(PART2_FEATURE) is not None:
        subs[PART2_FEATURE] = subscore(features[PART2_FEATURE], *PART2_ANCHORS)
    w = weights(part)
    total = sum(w[name] for name in subs)
    if not total:
        return None, subs
    return round(sum(subs[name] * w[name] for name in subs) / total, 4), subs
