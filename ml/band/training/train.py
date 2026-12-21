"""Train the band model (XGBoost) on the band-labelled IELTS candidates and measure it by cross-validation.

    cd ml/band
    uv run --extra training python training/train.py

Input: ``data/band/answers.jsonl`` (build_dataset.py). One training row per candidate: their features over all
their answers (:func:`band.features.test_features`), labelled with the band of their test. Clips of one
candidate never sit on both sides of a split.

The app's speaking test has three answers, a recorded test about fourteen. So the model is also scored on
*short tests*: three of a candidate's answers (their cue-card answer and two others), drawn at random; and
with ``--subsets N`` (default 5) N such short tests per candidate are added to the training rows, so the
model learns from noisier, app-like inputs too.

Models compared over ``--repeats`` x 5-fold cross-validation, stratified by band:
- ``mean``: always the average training band (what a model must beat);
- ``ridge``: linear regression, missing values filled with the median;
- ``xgboost``: the shipped model, shallow trees held to the directions of ``band.features.DIRECTION``.

Output:
- ``src/band/weights/model.json`` and ``meta.json``: XGBoost trained on every candidate, with the CV results;
- ``data/band/report.txt``: the comparison, per-band errors and feature importance; ``data/band/cv_predictions.csv``.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, read_jsonl

from band.api import WEIGHTS_DIR, round_band
from band.features import CRITERION, DIRECTION, FEATURES, MIN_SECONDS, test_features

PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 2,
    "eta": 0.05,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bynode": 0.8,
    "lambda": 2.0,
    "tree_method": "hist",
    "monotone_constraints": "(" + ",".join(str(DIRECTION[n]) for n in FEATURES) + ")",
    "nthread": 4,
}
ROUNDS = 300


def short_test(items: list[dict], rng: np.random.Generator, size: int = 3) -> list[dict]:
    """``size`` answers of one candidate, as the app's test has: their cue-card answer and random others."""
    long = [a for a in items if a["seconds"] >= MIN_SECONDS]
    if len(long) <= size:
        return long or items
    cue = [a for a in long if a.get("part") == 2]
    chosen = [cue[rng.integers(len(cue))]] if cue else []
    rest = [a for a in long if a not in chosen]
    picks = rng.choice(len(rest), size - len(chosen), replace=False)
    return chosen + [rest[i] for i in picks]


def matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[np.nan if r[n] is None else r[n] for n in FEATURES] for r in rows], dtype=np.float32)


def fit_xgb(x: np.ndarray, y: np.ndarray, seed: int = 0):
    import xgboost as xgb

    params = {**PARAMS, "seed": seed, "base_score": float(np.mean(y))}
    return xgb.train(params, xgb.DMatrix(x, label=y, feature_names=list(FEATURES)), ROUNDS)


def predict_xgb(booster, x: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    return booster.predict(xgb.DMatrix(x, feature_names=list(FEATURES)))


def fit_ridge(x: np.ndarray, y: np.ndarray):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-1, 3, 20))).fit(x, y)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score

    rounded = np.array([round_band(p) for p in pred])
    return {
        "mae": float(np.mean(np.abs(pred - y))),
        "mae_rounded": float(np.mean(np.abs(rounded - y))),
        "exact": float(np.mean(rounded == y)),
        "within_half": float(np.mean(np.abs(rounded - y) <= 0.5)),
        "spearman": float(spearmanr(pred, y).statistic),
        "qwk": float(cohen_kappa_score((y * 2).astype(int), (rounded * 2).astype(int), weights="quadratic")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", default=str(DATA_DIR / "answers.jsonl"))
    parser.add_argument("--repeats", type=int, default=10, help="times the 5-fold CV is repeated")
    parser.add_argument("--subsets", type=int, default=5, help="short tests per candidate added to training")
    parser.add_argument("--weights", default=str(WEIGHTS_DIR))
    parser.add_argument("--report", default=str(DATA_DIR))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from sklearn.model_selection import RepeatedStratifiedKFold

    by_candidate = defaultdict(list)
    for answer in read_jsonl(args.answers):
        by_candidate[answer["candidate"]].append(answer)
    names = sorted(by_candidate)
    y = np.array([by_candidate[n][0]["band"] for n in names])
    full = matrix([test_features(by_candidate[n]) for n in names])
    rng = np.random.default_rng(args.seed)
    # Short tests: for training (args.subsets per candidate) and, separately, for evaluation (5 per candidate).
    train_short = {n: matrix([test_features(short_test(by_candidate[n], rng)) for _ in range(args.subsets)])
                   for n in names} if args.subsets else {}
    eval_short = {n: matrix([test_features(short_test(by_candidate[n], rng)) for _ in range(5)]) for n in names}
    print(f"{len(names)} candidates, bands {y.min():g}-{y.max():g}; {len(FEATURES)} features")

    strata = np.digitize(y, [6.25, 6.75])  # <= 6.0, 6.5, >= 7.0: every fold gets some of each
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    models = ("mean", "ridge", "xgboost")
    preds = {m: np.zeros((args.repeats, len(names))) for m in models}
    preds_short = {m: np.zeros((args.repeats, len(names), 5)) for m in models}
    for k, (train, test) in enumerate(folds.split(full, strata)):
        repeat = k // 5
        x_train, y_train = full[train], y[train]
        if args.subsets:
            x_train = np.vstack([x_train] + [train_short[names[i]] for i in train])
            y_train = np.concatenate([y_train] + [np.full(args.subsets, y[i]) for i in train])
        booster, ridge = fit_xgb(x_train, y_train, seed=k), fit_ridge(x_train, y_train)
        for i in test:
            preds["mean"][repeat, i] = y[train].mean()
            preds_short["mean"][repeat, i] = y[train].mean()
        preds["xgboost"][repeat, test] = predict_xgb(booster, full[test])
        preds["ridge"][repeat, test] = ridge.predict(full[test])
        for i in test:
            preds_short["xgboost"][repeat, i] = predict_xgb(booster, eval_short[names[i]])
            preds_short["ridge"][repeat, i] = ridge.predict(eval_short[names[i]])

    results = {}
    for m in models:
        per_repeat = [metrics(y, preds[m][r]) for r in range(args.repeats)]
        per_repeat_short = [metrics(np.repeat(y, 5), preds_short[m][r].ravel()) for r in range(args.repeats)]
        results[m] = {
            "full": {key: float(np.mean([p[key] for p in per_repeat])) for key in per_repeat[0]},
            "full_sd": {key: float(np.std([p[key] for p in per_repeat])) for key in per_repeat[0]},
            "short": {key: float(np.mean([p[key] for p in per_repeat_short])) for key in per_repeat_short[0]},
        }

    lines = [f"{len(names)} candidates, {sum(map(len, by_candidate.values()))} answers; {args.repeats} x 5-fold CV, "
             f"{args.subsets} short tests per candidate added to training", ""]
    header = f"{'model':10s} {'test':6s}" + "".join(f"{k:>13s}" for k in results["mean"]["full"])
    lines.append(header)
    for m in models:
        for kind in ("full", "short"):
            values = results[m][kind]
            cells = "".join(f"{values[k]:>13.3f}" if not np.isnan(values[k]) else f"{'-':>13s}" for k in values)
            lines.append(f"{m:10s} {kind:6s}" + cells)
    lines += ["", "full = all of a candidate's answers; short = 3 answers (cue card + 2), as in the app.",
              "mae is unrounded; the rest use the prediction rounded to the half band. Spread of xgboost full MAE "
              f"over repeats: {results['xgboost']['full_sd']['mae']:.3f}.", ""]

    mean_pred = preds["xgboost"].mean(axis=0)
    lines.append("xgboost, full tests, per band (CV prediction averaged over repeats)")
    lines.append(f"{'band':>6s}{'n':>5s}{'mean pred':>12s}{'mae':>8s}")
    for b in sorted(set(y)):
        mask = y == b
        lines.append(f"{b:>6.1f}{mask.sum():>5d}{mean_pred[mask].mean():>12.2f}{np.abs(mean_pred[mask] - b).mean():>8.2f}")

    # Final model on every candidate (full tests plus short tests).
    x_all, y_all = full, y
    if args.subsets:
        x_all = np.vstack([full] + [train_short[n] for n in names])
        y_all = np.concatenate([y] + [np.full(args.subsets, b) for b in y])
    booster = fit_xgb(x_all, y_all, seed=args.seed)
    import xgboost as xgb

    contribs = booster.predict(xgb.DMatrix(full, feature_names=list(FEATURES)), pred_contribs=True)
    shap = np.abs(contribs[:, :-1]).mean(axis=0)
    order = np.argsort(-shap)
    lines += ["", "Feature importance: mean |SHAP| over candidates, in bands (final model)"]
    for i in order:
        lines.append(f"  {FEATURES[i]:30s} {CRITERION[FEATURES[i]]:14s} {shap[i]:.3f}")
    report = "\n".join(lines)
    print(report)

    weights = Path(args.weights)
    weights.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(weights / "model.json"))
    meta = {
        "features": list(FEATURES),
        "params": PARAMS,
        "rounds": ROUNDS,
        "candidates": len(names),
        "band_range": [float(y.min()), float(y.max())],
        "band_counts": {f"{b:g}": int((y == b).sum()) for b in sorted(set(y))},
        "short_tests_per_candidate": args.subsets,
        "cv": {m: {"full": results[m]["full"], "short": results[m]["short"]} for m in models},
        "importance": {FEATURES[i]: round(float(shap[i]), 4) for i in order},
    }
    (weights / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    out = Path(args.report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    with open(out / "cv_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate", "band", "xgboost", "ridge"])
        for i, n in enumerate(names):
            writer.writerow([n, y[i], round(float(mean_pred[i]), 3), round(float(preds["ridge"][:, i].mean()), 3)])
    print(f"\nmodel written to {weights}")


if __name__ == "__main__":
    main()
