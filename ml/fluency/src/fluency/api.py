"""Public entry points of the module: :func:`load_models` and :func:`analyze`.

Fluency is measured from two inputs: the waveform, for silent pauses (:mod:`fluency.acoustics`), and
the transcript's words with their timestamps, for syllables, fillers, clause boundaries and repetitions
(:mod:`fluency.text`). Word timestamps only place a pause between two words; how long a pause lasts
always comes from the audio, because Parakeet's word ends run into the next word.
"""

import numpy as np

from . import acoustics, scoring, text

#: A silence this long or longer is a pause.
MIN_PAUSE_SECONDS = 0.25
#: A pause this long or longer is a long pause.
LONG_PAUSE_SECONDS = 1.0
#: Below either of these the rates are too noisy to trust: the result says so in ``reliable``.
MIN_RELIABLE_SECONDS = 15.0
MIN_RELIABLE_WORDS = 30
#: Length of the Part 2 long turn, seconds.
PART2_SECONDS = 120.0


def load_models(device=None):
    """Nothing to train or download: loads the pronouncing dictionary once. Kept for the module contract."""
    text.load_dictionary()


def models_loaded():
    return True


def _timed_words(words):
    out = []
    for w in words or []:
        try:
            start, end = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        word = str(w.get("word") or "")
        if text.clean(word) and np.isfinite(start) and np.isfinite(end) and 0 <= start <= end:
            out.append({"word": word, "start": start, "end": end})
    out.sort(key=lambda w: w["start"])
    return out


def _per_minute(count, seconds):
    return round(count * 60 / seconds, 3)


def analyze(waveform, words, part=None):
    """Fluency of one spoken answer. Returns a JSON-serializable dict:

    - ``score``: 0-1, the weighted sub-scores (``None`` when there is no speech);
    - ``reliable``: False for answers under 15 s or 30 words, whose rates are noisy;
    - ``subscores``: every scored feature mapped to 0-1 (1 = fluent);
    - ``features``: the raw measures (see the README);
    - ``pauses``: silences of 0.25 s or more between words, each with ``start``, ``end``, ``duration``,
      ``kind`` (``"boundary"``: at a clause break; ``"mid_clause"``: a hesitation), ``long`` (1 s or more)
      and ``after`` (the word before it);
    - ``fillers``: "um", "uh" and the like, as written by the transcriber, with ``word`` and ``start``;
    - ``repetitions``: repeated words or phrases, with ``text``, ``start`` and ``end``;
    - ``warnings``: limits of this result, for the person reading it.

    ``waveform`` is 16 kHz mono float32; ``words`` are the transcriber's words, each with ``word``,
    ``start`` and ``end`` in seconds (Parakeet's output); ``part`` is the IELTS Speaking part (1, 2 or 3),
    which adds the Part 2 coverage measure for 2.
    """
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError(f"expected a mono waveform (1-D array), got shape {waveform.shape}")
    if part not in (None, 1, 2, 3):
        raise ValueError("part must be 1, 2, 3 or None")

    timed = _timed_words(words)
    spoken = [w for w in timed if not text.is_filler(w["word"])]
    fillers = [{"word": text.clean(w["word"]), "start": w["start"]} for w in timed if text.is_filler(w["word"])]
    warnings = ["Pauses are measured from the audio: background noise or a second voice in the recording "
                "hides some of them."]
    if not spoken:
        return {"score": None, "reliable": False, "subscores": {}, "features": {}, "pauses": [], "fillers": [],
                "repetitions": [], "warnings": warnings + ["No speech was found."]}

    start = spoken[0]["start"]
    end = min(max(w["end"] for w in spoken), len(waveform) / acoustics.SAMPLE_RATE)
    duration = max(end - start, 1e-3)

    # Pauses: silences in the audio, placed between two words by the words' start times.
    pauses = []
    starts = [w["start"] for w in spoken]
    for p_start, p_end in acoustics.silences(acoustics.measure(waveform), MIN_PAUSE_SECONDS, start, end):
        mid = (p_start + p_end) / 2
        n_before = sum(s <= mid for s in starts)
        if n_before == 0 or n_before == len(spoken):
            continue
        prev_word, next_word = spoken[n_before - 1]["word"], spoken[n_before]["word"]
        boundary = text.ends_clause(prev_word) or text.clean(next_word) in text.CLAUSE_STARTERS
        length = round(p_end - p_start, 3)
        pauses.append({"start": p_start, "end": p_end, "duration": length,
                       "kind": "boundary" if boundary else "mid_clause",
                       "long": length >= LONG_PAUSE_SECONDS, "after": prev_word})

    # Runs: stretches of words between pauses and fillers.
    breaks = sorted([p["end"] for p in pauses] + [f["start"] for f in fillers])
    syllables = [text.syllables(w["word"]) for w in spoken]
    run_syllables = {}
    for s, n in zip(starts, syllables):
        run = int(np.searchsorted(breaks, s, side="right"))
        run_syllables[run] = run_syllables.get(run, 0) + n
    total_syllables = sum(syllables)

    pause_time = sum(p["duration"] for p in pauses)
    speaking_time = max(duration - pause_time, 1e-3)

    repetitions = [{"text": " ".join(text.clean(w["word"]) for w in spoken[a:b]),
                    "start": spoken[a]["start"], "end": spoken[b - 1]["end"]}
                   for a, b in text.repetitions([w["word"] for w in spoken])]

    features = {
        "articulation_rate": round(total_syllables / speaking_time, 3),
        "speech_rate": round(total_syllables / duration, 3),
        "pause_ratio": round(pause_time / duration, 4),
        "mean_length_of_run": round(total_syllables / max(1, len(run_syllables)), 3),
        "mid_clause_pauses_per_minute": _per_minute(sum(p["kind"] == "mid_clause" for p in pauses), duration),
        "boundary_pauses_per_minute": _per_minute(sum(p["kind"] == "boundary" for p in pauses), duration),
        "long_pauses_per_minute": _per_minute(sum(p["long"] for p in pauses), duration),
        "fillers_per_minute": _per_minute(len(fillers), duration),
        "repetitions_per_100_words": round(100 * len(repetitions) / len(spoken), 3),
        "part2_coverage": round(min(1.0, duration / PART2_SECONDS), 4) if part == 2 else None,
        "word_count": len(spoken),
        "syllable_count": total_syllables,
        "answer_seconds": round(duration, 3),
        "speaking_seconds": round(speaking_time, 3),
    }
    score, subscores = scoring.score(features, part)

    reliable = duration >= MIN_RELIABLE_SECONDS and len(spoken) >= MIN_RELIABLE_WORDS
    if not reliable:
        warnings.append("The answer is short: rates from under 15 seconds or 30 words are noisy.")

    return {
        "score": score,
        "reliable": reliable,
        "subscores": subscores,
        "features": features,
        "pauses": pauses,
        "fillers": fillers,
        "repetitions": repetitions,
        "warnings": warnings,
    }
