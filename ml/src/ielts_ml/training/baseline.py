"""Frozen wav2vec2 embeddings with a ridge regression head.

Extracts mean-pooled hidden states from every transformer layer for each answer
clip, cross-validates a ridge regressor per layer by speaker, then refits the
best layer on all speakers and saves it for prediction.

    uv run python -m ielts_ml.training.baseline
"""

import argparse
import json

import joblib
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2Model

from ielts_ml.training.data import (
    BASE_MODEL,
    HF_CACHE_DIR,
    SAMPLE_RATE,
    SCORER_DIR,
    Clip,
    cached_audio,
    discover_clips,
    evaluate,
    format_metrics,
    mean_baseline,
    prepare_cache,
    speaker_folds,
    speaker_scores,
    to_float,
)

WINDOW_SECONDS = 20
FEATURES_PATH = SCORER_DIR / "baseline_features.npz"
MODEL_PATH = SCORER_DIR / "baseline.joblib"
ALPHAS = np.logspace(0, 5, 11)


def load_encoder(device: torch.device) -> Wav2Vec2Model:
    encoder = Wav2Vec2Model.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE_DIR)
    return encoder.to(device).eval()


def normalize(window: np.ndarray) -> np.ndarray:
    return (window - window.mean()) / (window.std() + 1e-7)


@torch.inference_mode()
def embed(
    encoder: Wav2Vec2Model, audio: np.ndarray, device: torch.device
) -> np.ndarray:
    """Return mean-pooled hidden states, shape [layers + 1, hidden], for one recording."""
    size = WINDOW_SECONDS * SAMPLE_RATE
    starts = range(
        0, max(len(audio) - SAMPLE_RATE, 1), size
    )  # skip a final window under 1 s
    pooled, weights = [], []
    for start in starts:
        window = audio[start : start + size]
        inputs = torch.from_numpy(normalize(window)).to(device)[None]
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            states = encoder(inputs, output_hidden_states=True).hidden_states
        pooled.append(torch.stack(states)[:, 0].float().mean(dim=1).cpu().numpy())
        weights.append(len(window))
    return np.average(np.stack(pooled), axis=0, weights=weights)


def extract_features(clips: list[Clip], device: torch.device) -> np.ndarray:
    keys = [str(clip.path) for clip in clips]
    if FEATURES_PATH.exists():
        stored = np.load(FEATURES_PATH, allow_pickle=False)
        if list(stored["keys"]) == keys:
            print(f"Using cached embeddings from {FEATURES_PATH}")
            return stored["features"]

    print("Extracting frozen wav2vec2 embeddings")
    encoder = load_encoder(device)
    features = []
    for index, clip in enumerate(clips, 1):
        features.append(embed(encoder, to_float(cached_audio(clip)), device))
        if index % 100 == 0 or index == len(clips):
            print(f"  embedded {index}/{len(clips)} clips")
    features = np.stack(features).astype(np.float32)
    SCORER_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES_PATH, features=features, keys=np.array(keys))
    return features


def make_regressor():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def cross_validate(features, clips, folds, layer):
    """Train on clips of the other folds and score each held-out speaker."""
    clip_folds = np.array([folds[clip.speaker] for clip in clips])
    bands = np.array([clip.band for clip in clips])
    predictions = np.zeros(len(clips))
    for fold in sorted(set(folds.values())):
        held_out = clip_folds == fold
        regressor = make_regressor().fit(features[~held_out, layer], bands[~held_out])
        predictions[held_out] = regressor.predict(features[held_out, layer])
    return speaker_scores(clips, predictions.tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = discover_clips()
    truth = {clip.speaker: clip.band for clip in clips}
    print(f"{len(clips)} answer clips from {len(truth)} speakers, device {device}")
    prepare_cache(clips)

    features = extract_features(clips, device)
    folds = speaker_folds(clips, args.folds, args.seed)

    print(f"\n{args.folds}-fold cross-validation by speaker (speaker-level scores)")
    print(format_metrics("predict training mean", mean_baseline(clips, folds)))
    results = {}
    for layer in range(features.shape[1]):
        results[layer] = evaluate(truth, cross_validate(features, clips, folds, layer))
        print(format_metrics(f"layer {layer}", results[layer]))

    best = min(results, key=lambda layer: results[layer]["mae"])
    print(
        f"\nBest layer: {best} (picked on the same folds, so its scores are slightly optimistic)"
    )

    bands = np.array([clip.band for clip in clips])
    regressor = make_regressor().fit(features[:, best], bands)
    joblib.dump(
        {"layer": best, "regressor": regressor, "base_model": BASE_MODEL}, MODEL_PATH
    )
    (SCORER_DIR / "baseline_cv.json").write_text(
        json.dumps({"best_layer": best, "layers": results}, indent=2)
    )
    print(f"Saved baseline trained on all speakers to {MODEL_PATH}")


if __name__ == "__main__":
    main()
