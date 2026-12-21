"""The features the band model reads, built from the results of the other modules.

This module never imports another ML module: it reads their results, as their ``analyze()`` returns them.
Training and the server both build features with these functions, so a model sees the same numbers in both.

One *answer* is a dict with:

- ``seconds``: its length;
- ``text``: Parakeet's transcript;
- ``pronunciation``: the ``phonemes.analyze()`` result (``scores``, ``words``), or ``None``;
- ``fluency``: the ``fluency.analyze()`` result (``features``), or ``None``;
- ``language``: the ``language.analyze()`` result (``vocabulary``, ``grammar``), or ``None``.

A *test* is a list of answers. :func:`test_features` turns it into one row: every per-answer feature as the mean
over the answers, weighted by their length (short answers say less), and the vocabulary measures over all
the words at once. Every feature is a rate, a ratio or a score, never a count, so a three-answer test in
the app and a fourteen-answer recorded test are on the same scale.
"""

import math
import re

#: Answers shorter than this are left out of the means when the test has longer ones: a two-second
#: "Yes, I do." has no measurable fluency, and the fluency calibration left them out too.
MIN_SECONDS = 8.0

#: Raw fluency measures, from ``fluency.analyze()["features"]`` (not its 0-1 sub-scores: those were tuned on
#: the same band-labelled candidates this model is trained on).
FLUENCY = (
    "mean_length_of_run",
    "repetitions_per_100_words",
    "articulation_rate",
    "speech_rate",
    "mid_clause_pauses_per_minute",
    "pause_ratio",
    "long_pauses_per_minute",
    "fillers_per_minute",
)
#: ``phonemes.analyze()["scores"]``, 0-100.
PRONUNCIATION = ("pron_total", "pron_accuracy", "pron_fluency", "pron_prosodic", "pron_unclear_ratio")
#: ``language.analyze()``, 0-10 (Gemini).
LANGUAGE = ("vocabulary_score", "grammar_score")
#: Computed here from the transcript, over the whole test.
LEXICAL = ("mtld", "mean_word_length", "long_word_ratio")

#: The model's inputs, in order.
FEATURES = FLUENCY + PRONUNCIATION + LANGUAGE + LEXICAL

#: The IELTS criterion each feature speaks to, for explaining a prediction.
CRITERION = {
    **{name: "fluency" for name in FLUENCY},
    **{name: "pronunciation" for name in PRONUNCIATION},
    "vocabulary_score": "vocabulary",
    "grammar_score": "grammar",
    **{name: "vocabulary" for name in LEXICAL},
}

#: +1: a higher value never lowers the band; -1: never raises it; 0: free. The model is held to these
#: (XGBoost monotone constraints), so with 73 candidates it cannot learn that more fillers help.
DIRECTION = {
    "mean_length_of_run": 1,
    "repetitions_per_100_words": -1,
    "articulation_rate": 1,
    "speech_rate": 1,
    "mid_clause_pauses_per_minute": -1,
    "pause_ratio": -1,
    "long_pauses_per_minute": -1,
    "fillers_per_minute": -1,
    "pron_total": 1,
    "pron_accuracy": 1,
    "pron_fluency": 1,
    "pron_prosodic": 1,
    "pron_unclear_ratio": -1,
    "vocabulary_score": 1,
    "grammar_score": 1,
    "mtld": 1,
    "mean_word_length": 1,
    "long_word_ratio": 1,
}

FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"}
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokens(text: str) -> list[str]:
    """Lower-case words of a transcript, fillers left out."""
    return [w for w in _WORD.findall((text or "").lower()) if w not in FILLERS]


def _mtld_pass(words: list[str], threshold: float) -> float:
    factors, types, count = 0.0, set(), 0
    for word in words:
        types.add(word)
        count += 1
        if len(types) / count <= threshold:
            factors += 1
            types, count = set(), 0
    if count:
        ttr = len(types) / count
        factors += (1 - ttr) / (1 - threshold) if ttr < 1 else 0.0
    return len(words) / factors if factors else float(len(words))


def mtld(words: list[str], threshold: float = 0.72) -> float | None:
    """Measure of Textual Lexical Diversity (McCarthy and Jarvis 2010), forwards and backwards averaged.

    Unlike the type-token ratio it does not fall as the text gets longer. ``None`` under 50 words.
    """
    if len(words) < 50:
        return None
    return (_mtld_pass(words, threshold) + _mtld_pass(words[::-1], threshold)) / 2


def answer_features(answer: dict) -> dict:
    """The per-answer features (fluency, pronunciation, language); missing ones are ``None``."""
    row: dict = {name: None for name in FLUENCY + PRONUNCIATION + LANGUAGE}
    fluency = answer.get("fluency") or {}
    for name in FLUENCY:
        value = (fluency.get("features") or {}).get(name)
        row[name] = float(value) if value is not None else None
    pronunciation = answer.get("pronunciation") or {}
    scores = pronunciation.get("scores") or {}
    for target in ("total", "accuracy", "fluency", "prosodic"):
        if scores.get(target) is not None:
            row[f"pron_{target}"] = float(scores[target])
    words = pronunciation.get("words") or []
    if scores and words:
        row["pron_unclear_ratio"] = sum(bool(w.get("unclear")) for w in words) / len(words)
    language = answer.get("language") or {}
    for name, key in (("vocabulary_score", "vocabulary"), ("grammar_score", "grammar")):
        score = (language.get(key) or {}).get("score")
        row[name] = float(score) if score is not None else None
    return row


def test_features(answers: list[dict], min_seconds: float = MIN_SECONDS) -> dict:
    """One row of :data:`FEATURES` for a whole test. A feature no answer has is ``None`` (missing for XGBoost)."""
    long_enough = [a for a in answers if (a.get("seconds") or 0) >= min_seconds]
    used = long_enough or list(answers)
    rows = [(answer_features(a), max(float(a.get("seconds") or 0), 1.0)) for a in used]
    out: dict = {}
    for name in FLUENCY + PRONUNCIATION + LANGUAGE:
        pairs = [(row[name], weight) for row, weight in rows if row[name] is not None and math.isfinite(row[name])]
        total = sum(w for _, w in pairs)
        out[name] = sum(v * w for v, w in pairs) / total if pairs else None
    words = [w for a in used for w in tokens(a.get("text", ""))]
    out["mtld"] = mtld(words)
    out["mean_word_length"] = sum(map(len, words)) / len(words) if words else None
    out["long_word_ratio"] = sum(len(w) >= 7 for w in words) / len(words) if words else None
    return out
