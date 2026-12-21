"""Charts of the band model, from what train.py wrote, as PNGs for a report.

    cd ml/band
    uv run --extra training python training/plot.py

Inputs: ``src/band/weights/meta.json`` (cross-validation scores, feature importance) and
``data/band/cv_predictions.csv`` (every candidate's band and their cross-validated prediction, averaged over
the CV repeats). Output, in ``data/band/charts/``:

1. ``1_band_distribution.png``: candidates per band (how unbalanced the data is);
2. ``2_model_comparison.png``: mean absolute error of each model, full and 3-answer tests;
3. ``3_within_half_band.png``: share of predictions within half a band, per model;
4. ``4_predicted_vs_actual.png``: every candidate's cross-validated prediction against their band;
5. ``5_error_per_band.png``: mean absolute error per band, with the number of candidates;
6. ``6_confusion_matrix.png``: band against the rounded prediction;
7. ``7_feature_importance.png``: mean |SHAP| of every feature, coloured by IELTS criterion.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR

from band.api import WEIGHTS_DIR, round_band
from band.features import CRITERION

# Reference palette (dataviz skill), light mode: categorical slots in their fixed order, text inks, grid.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQUENTIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CRITERIA = ["fluency", "pronunciation", "vocabulary", "grammar"]
MODEL_NAMES = {"mean": "Always the average", "ridge": "Ridge (linear)", "xgboost": "XGBoost"}
FEATURE_NAMES = {
    "mean_length_of_run": "Mean length of run", "repetitions_per_100_words": "Repetitions / 100 words",
    "articulation_rate": "Articulation rate", "speech_rate": "Speech rate",
    "mid_clause_pauses_per_minute": "Mid-clause pauses / min", "pause_ratio": "Pause ratio",
    "long_pauses_per_minute": "Long pauses / min", "fillers_per_minute": "Fillers / min",
    "pron_total": "Pronunciation total", "pron_accuracy": "Pronunciation accuracy",
    "pron_fluency": "Pronunciation fluency", "pron_prosodic": "Pronunciation prosody",
    "pron_unclear_ratio": "Unclear-word share", "vocabulary_score": "Vocabulary score (Gemini)",
    "grammar_score": "Grammar score (Gemini)", "mtld": "Lexical diversity (MTLD)",
    "mean_word_length": "Mean word length", "long_word_ratio": "Long-word share",
}


def style(plt) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def subtitle(ax, text: str) -> None:
    ax.text(0, 1.01, text, transform=ax.transAxes, color=TEXT_2, fontsize=9, va="bottom")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", default=str(WEIGHTS_DIR))
    parser.add_argument("--predictions", default=str(DATA_DIR / "cv_predictions.csv"))
    parser.add_argument("--out", default=str(DATA_DIR / "charts"))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    meta = json.loads((Path(args.weights) / "meta.json").read_text(encoding="utf-8"))
    with open(args.predictions, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["band"]) for r in rows])
    pred = np.array([float(r["xgboost"]) for r in rows])
    bands = sorted(set(y))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n, repeats = len(y), "10 x 5-fold cross-validation"

    # 1. Band distribution.
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = [int((y == b).sum()) for b in bands]
    ax.bar([f"{b:.1f}" for b in bands], counts, width=0.6, color=SERIES[0])
    for i, c in enumerate(counts):
        ax.text(i, c + 0.5, str(c), ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.set_ylim(0, max(counts) * 1.15)
    ax.set_title("Candidates per IELTS band", pad=22)
    subtitle(ax, f"{n} Nepali candidates; 54 of them are band 6.0 or 6.5")
    ax.set_xlabel("Band")
    ax.set_ylabel("Candidates")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "1_band_distribution.png")
    plt.close(fig)

    # 2 and 3. Model comparison: grouped bars, full vs 3-answer tests.
    models = ["mean", "ridge", "xgboost"]
    for name, key, label, fmt, scale in (
        ("2_model_comparison.png", "mae", "Mean absolute error (bands)", "{:.2f}", 1),
        ("3_within_half_band.png", "within_half", "Predictions within ±0.5 band (%)", "{:.0f}%", 100),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(models))
        width = 0.36
        for j, (test, test_label) in enumerate((("full", "Full test (~14 answers)"), ("short", "3-answer test (as in the app)"))):
            values = [meta["cv"][m][test][key] * scale for m in models]
            bars = ax.bar(x + (j - 0.5) * width, values, width, color=SERIES[j], edgecolor=SURFACE, linewidth=2,
                          label=test_label)
            for bar, v in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(v), ha="center",
                        va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [MODEL_NAMES[m] for m in models])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
        if key == "mae":
            ax.set_title("Prediction error by model (lower is better)", pad=22)
            subtitle(ax, f"Mean absolute error on unseen candidates, {repeats}")
        else:
            ax.set_ylim(0, 105)
            ax.set_title("Predictions within half a band (higher is better)", pad=22)
            subtitle(ax, "Guessing the average already scores 84%: the bands are bunched at 6.0-6.5")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        fig.savefig(out / name)
        plt.close(fig)

    # 4. Predicted vs actual.
    fig, ax = plt.subplots(figsize=(6.2, 6))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.08, 0.08, n)
    lo, hi = min(bands) - 0.5, max(bands) + 0.5
    ax.fill_between([lo, hi], [lo - 0.5, hi - 0.5], [lo + 0.5, hi + 0.5], color=SERIES[0], alpha=0.08, linewidth=0)
    ax.plot([lo, hi], [lo, hi], color=TEXT_2, linewidth=1, linestyle="--")
    ax.scatter(y + jitter, pred, s=42, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.text(hi - 0.05, hi - 0.12, "perfect prediction", color=TEXT_2, fontsize=8, ha="right", va="top", rotation=45,
            rotation_mode="anchor")
    ax.text(lo + 0.1, lo + 0.68, "±0.5 band", color=TEXT_2, fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks(bands, [f"{b:.1f}" for b in bands])
    ax.set_yticks(np.arange(lo + 0.5, hi, 0.5))
    ax.set_xlabel("Actual band (dots spread sideways so they do not overlap)")
    ax.set_ylabel("Predicted band (XGBoost)")
    ax.set_title("Predicted against actual band", pad=22)
    subtitle(ax, f"Each dot is a candidate, predicted while left out ({repeats}, averaged)")
    fig.savefig(out / "4_predicted_vs_actual.png")
    plt.close(fig)

    # 5. Error per band.
    fig, ax = plt.subplots(figsize=(7, 4))
    errors = [float(np.abs(pred[y == b] - b).mean()) for b in bands]
    ax.bar([f"{b:.1f}" for b in bands], errors, width=0.6, color=SERIES[0])
    for i, (e, c) in enumerate(zip(errors, counts)):
        ax.text(i, e + 0.015, f"{e:.2f}\nn={c}", ha="center", va="bottom", color=TEXT, fontsize=8)
    ax.set_ylim(0, max(errors) * 1.3)
    ax.set_title("Error per band", pad=22)
    subtitle(ax, "Mean absolute error (XGBoost); the rare bands at the ends are pulled toward 6.5")
    ax.set_xlabel("Actual band")
    ax.set_ylabel("Mean absolute error (bands)")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "5_error_per_band.png")
    plt.close(fig)

    # 6. Confusion matrix (sequential: one hue, light to dark).
    rounded = np.array([round_band(p) for p in pred])
    predicted_bands = sorted(set(rounded) | set(bands))
    matrix = np.array([[int(((y == a) & (rounded == p)).sum()) for p in predicted_bands] for a in bands])
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max(), aspect="auto")
    for i in range(len(bands)):
        for j in range(len(predicted_bands)):
            v = matrix[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                        color=SURFACE if v > matrix.max() * 0.55 else TEXT)
    ax.set_xticks(range(len(predicted_bands)), [f"{b:.1f}" for b in predicted_bands])
    ax.set_yticks(range(len(bands)), [f"{b:.1f}" for b in bands])
    ax.set_xlabel("Predicted band (rounded to the half band)")
    ax.set_ylabel("Actual band")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    exact = float((rounded == y).mean()) * 100
    within = float((np.abs(rounded - y) <= 0.5).mean()) * 100
    ax.set_title("Actual against predicted band", pad=22)
    subtitle(ax, f"Candidates per cell (XGBoost, prediction averaged over the CV repeats); exact {exact:.0f}%, "
                 f"within ±0.5 {within:.0f}%")
    fig.savefig(out / "6_confusion_matrix.png")
    plt.close(fig)

    # 7. Feature importance, coloured by criterion.
    importance = meta["importance"]
    names = sorted(importance, key=importance.get)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colors = [SERIES[CRITERIA.index(CRITERION[f])] for f in names]
    ax.barh([FEATURE_NAMES.get(f, f) for f in names], [importance[f] for f in names], height=0.7, color=colors,
            edgecolor=SURFACE, linewidth=1)
    for i, f in enumerate(names):
        ax.text(importance[f] + 0.002, i, f"{importance[f]:.3f}", va="center", fontsize=8, color=TEXT)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=SERIES[i], label=c.capitalize()) for i, c in enumerate(CRITERIA)],
              loc="lower right")
    ax.set_xlabel("Mean |SHAP value| (bands)")
    ax.grid(axis="y", visible=False)
    ax.set_title("What drives the predicted band", pad=22)
    subtitle(ax, "Average effect of each feature on the prediction (final XGBoost model)")
    fig.savefig(out / "7_feature_importance.png")
    plt.close(fig)

    print(f"7 charts written to {out}")


if __name__ == "__main__":
    main()
