"""Public entry points of the module: :func:`load_models` and :func:`analyze`."""

import json
import logging
import math
import threading
from pathlib import Path

import numpy as np

from .features import CRITERION, FEATURES, test_features

logger = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).parent / "weights"
#: Fewer seconds of speech than this over the test and the band is flagged unreliable.
MIN_TOTAL_SECONDS = 60.0

_booster = None
_meta: dict = {}
_lock = threading.Lock()


def load_models(device=None, weights_dir=None):
    """Load the trained model (``weights/model.json`` and ``weights/meta.json``) once.

    ``device`` is accepted for the module contract and ignored: the trees run on the CPU in microseconds.
    Raises ``FileNotFoundError`` when the model has not been trained (see ``training/train.py``).
    """
    global _booster, _meta
    with _lock:
        if _booster is not None:
            return
        folder = Path(weights_dir) if weights_dir else WEIGHTS_DIR
        model_path = folder / "model.json"
        if not model_path.exists():
            raise FileNotFoundError(f"no band model at {model_path}: run training/train.py")
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(model_path))
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if list(meta["features"]) != list(FEATURES):
            raise ValueError("weights/meta.json lists other features than band.features.FEATURES: retrain")
        _booster, _meta = booster, meta
    logger.info("band model loaded (%s candidates)", _meta.get("candidates"))


def models_loaded():
    """True once :func:`load_models` has loaded the model."""
    return _booster is not None


def round_band(value: float) -> float:
    """To the nearest half band, as IELTS reports it (6.25 goes up to 6.5, 6.75 to 7.0)."""
    return math.floor(value * 2 + 0.5) / 2


def analyze(answers):
    """Predict the overall IELTS Speaking band of a test from its answers.

    ``answers`` is a list of dicts, one per answer (see :mod:`band.features`): ``seconds``, ``text``, and the
    results of the other modules for it, ``pronunciation``, ``fluency`` and ``language`` (any may be ``None``).

    Returns a JSON-serializable dict:

    - ``band``: the prediction rounded to the nearest half band; ``band_raw``: unrounded;
    - ``criteria``: how far each criterion (``fluency``, ``pronunciation``, ``vocabulary``, ``grammar``)
      moved the prediction from the average training band, in bands (SHAP values summed per criterion);
    - ``features``: the inputs, ``None`` where missing; ``contributions``: SHAP value of every feature;
    - ``baseline``: the band predicted with no information (the training average);
    - ``reliable`` and ``warnings``.
    """
    if not answers:
        raise ValueError("no answers")
    load_models()
    import xgboost as xgb

    features = test_features(answers)
    row = np.array([[np.nan if features[n] is None else features[n] for n in FEATURES]], dtype=np.float32)
    matrix = xgb.DMatrix(row, feature_names=list(FEATURES))
    raw = float(_booster.predict(matrix)[0])
    shap = _booster.predict(matrix, pred_contribs=True)[0]
    contributions = {name: round(float(v), 4) for name, v in zip(FEATURES, shap[:-1])}
    criteria: dict = {}
    for name, value in contributions.items():
        criteria[CRITERION[name]] = round(criteria.get(CRITERION[name], 0.0) + value, 4)

    warnings = []
    seconds = sum(float(a.get("seconds") or 0) for a in answers)
    if seconds < MIN_TOTAL_SECONDS:
        warnings.append(f"Only {seconds:.0f} s of speech: the band is a rough guess.")
    missing = sorted({CRITERION[n] for n in FEATURES if features[n] is None})
    if missing:
        warnings.append("Not assessed: " + ", ".join(missing) + ". The band was predicted without it.")
    low, high = _meta.get("band_range", [None, None])
    if low is not None and (raw <= low + 0.25 or raw >= high - 0.25):
        warnings.append(f"The model was trained on bands {low:g} to {high:g} only: it cannot tell bands beyond them.")

    return {
        "band": round_band(raw),
        "band_raw": round(raw, 3),
        "baseline": round(float(shap[-1]), 3),
        "criteria": criteria,
        "features": {n: (None if v is None else round(float(v), 4)) for n, v in features.items()},
        "contributions": contributions,
        "reliable": seconds >= MIN_TOTAL_SECONDS and not missing,
        "warnings": warnings,
    }
