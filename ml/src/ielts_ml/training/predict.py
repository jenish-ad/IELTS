"""Estimate an IELTS speaking band from candidate answer recordings.

    uv run python -m ielts_ml.training.predict path/to/answer.wav
    uv run python -m ielts_ml.training.predict path/to/folder_of_answers --model finetuned

Pass several answers from the same candidate (a folder, or several files) for
a more reliable estimate: the overall band is the mean over all of them.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from ielts_ml.training.data import SAMPLE_RATE, load_audio, round_band

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac"}


def collect_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            # A dataset folder: use the candidate answer clips, not the examiner questions.
            clips = (
                sorted((path / "clips").glob("*-answer.wav"))
                if (path / "clips").is_dir()
                else []
            )
            files += clips or sorted(
                p for p in path.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise FileNotFoundError("No audio files found")
    return files


class FinetunedPredictor:
    def __init__(self, device: torch.device):
        from ielts_ml.training.finetune import FINETUNED_DIR, BandScorer

        config = json.loads((FINETUNED_DIR / "config.json").read_text())
        self.model = BandScorer(config["base_model"], pretrained=False)
        self.model.load_state_dict(
            torch.load(FINETUNED_DIR / "model.pt", map_location="cpu")
        )
        self.model.to(device).eval()
        self.device = device
        self.mean, self.std = config["label_mean"], config["label_std"]
        self.window = int(config["window_seconds"] * SAMPLE_RATE)

    def __call__(self, audio: np.ndarray) -> float:
        from ielts_ml.training.finetune import predict_audio

        return (
            predict_audio(self.model, audio, self.device, self.window) * self.std
            + self.mean
        )


class BaselinePredictor:
    def __init__(self, device: torch.device):
        from ielts_ml.training.baseline import MODEL_PATH, load_encoder

        saved = joblib.load(MODEL_PATH)
        self.layer, self.regressor = saved["layer"], saved["regressor"]
        self.encoder = load_encoder(device)
        self.device = device

    def __call__(self, audio: np.ndarray) -> float:
        from ielts_ml.training.baseline import embed

        features = embed(self.encoder, audio, self.device)[self.layer]
        return float(self.regressor.predict(features[None])[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="audio files or folders")
    parser.add_argument(
        "--model", choices=["baseline", "finetuned"], default="baseline"
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = (
        FinetunedPredictor if args.model == "finetuned" else BaselinePredictor
    )(device)

    files = collect_files(args.paths)
    scores, durations = [], []
    for path in files:
        audio = load_audio(path)
        scores.append(predictor(audio))
        durations.append(len(audio) / SAMPLE_RATE)

    overall = float(np.mean(scores))
    result = {
        "model": args.model,
        "estimated_band": float(round_band(overall)),
        "raw_score": round(overall, 3),
        "answers": [
            {"file": str(p), "seconds": round(d, 1), "raw_score": round(s, 3)}
            for p, d, s in zip(files, durations, scores)
        ],
    }
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for answer in result["answers"]:
        print(
            f"{answer['raw_score']:5.2f}  {answer['seconds']:6.1f}s  {Path(answer['file']).name}"
        )
    print(
        f"\nEstimated band: {result['estimated_band']}  (raw {result['raw_score']}, {len(files)} answers)"
    )
    if len(files) < 5:
        print("Note: few answers were given, so this estimate is less reliable.")


if __name__ == "__main__":
    main()
