"""Fine-tune wav2vec2-base to regress the IELTS speaking band.

Cross-validate by speaker (reports honest held-out scores):
    uv run python -m ielts_ml.training.finetune --cv

Train the final model on every speaker and save it for prediction:
    uv run python -m ielts_ml.training.finetune --full
"""

import argparse
import json
import math
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import Wav2Vec2Model, get_linear_schedule_with_warmup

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

FINETUNED_DIR = SCORER_DIR / "finetuned"


class BandScorer(nn.Module):
    """wav2vec2 encoder, learned layer weighting, masked mean pooling, and a regression head."""

    def __init__(self, base_model: str = BASE_MODEL, pretrained: bool = True):
        super().__init__()
        options = {"layerdrop": 0.05, "mask_time_prob": 0.05, "cache_dir": HF_CACHE_DIR}
        if pretrained:
            self.encoder = Wav2Vec2Model.from_pretrained(base_model, **options)
        else:
            from transformers import Wav2Vec2Config

            config = Wav2Vec2Config.from_pretrained(base_model, **options)
            self.encoder = Wav2Vec2Model(config)
        self.encoder.freeze_feature_encoder()
        config = self.encoder.config
        self.layer_weights = nn.Parameter(torch.zeros(config.num_hidden_layers + 1))
        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Dropout(0.2),
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, audio: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # wav2vec2-base uses group norm, so it expects zero padding and no attention mask.
        states = self.encoder(audio, output_hidden_states=True).hidden_states
        weights = torch.softmax(self.layer_weights, dim=0)
        hidden = (weights[:, None, None, None] * torch.stack(states)).sum(dim=0)
        frames = self.encoder._get_feat_extract_output_lengths(lengths)
        mask = (
            torch.arange(hidden.shape[1], device=hidden.device)[None] < frames[:, None]
        )
        pooled = (hidden * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.head(pooled).squeeze(-1)


def normalize(audio: np.ndarray) -> np.ndarray:
    return (audio - audio.mean()) / (audio.std() + 1e-7)


def collate(windows: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(window) for window in windows])
    batch = torch.zeros(len(windows), int(lengths.max()))
    for row, window in enumerate(windows):
        batch[row, : len(window)] = torch.from_numpy(normalize(window))
    return batch, lengths


class CropDataset(Dataset):
    """A random crop of each training clip, with its normalised band as the target."""

    def __init__(
        self, clips: list[Clip], crop_samples: int, label_mean: float, label_std: float
    ):
        self.clips = clips
        self.crop = crop_samples
        self.mean, self.std = label_mean, label_std

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int):
        clip = self.clips[index]
        audio = cached_audio(clip, mmap=True)
        start = random.randint(0, max(len(audio) - self.crop, 0))
        window = to_float(audio[start : start + self.crop])
        return window, (clip.band - self.mean) / self.std


def train_collate(items):
    audio, lengths = collate([window for window, _ in items])
    return (
        audio,
        lengths,
        torch.tensor([label for _, label in items], dtype=torch.float32),
    )


def balanced_sampler(clips: list[Clip]) -> WeightedRandomSampler:
    """Give every speaker equal weight, then boost rare bands by 1/sqrt(speakers in band)."""
    clips_per_speaker = Counter(clip.speaker for clip in clips)
    band_of = {clip.speaker: clip.band for clip in clips}
    speakers_per_band = Counter(band_of.values())
    weights = [
        1 / clips_per_speaker[clip.speaker] / math.sqrt(speakers_per_band[clip.band])
        for clip in clips
    ]
    return WeightedRandomSampler(weights, num_samples=len(clips), replacement=True)


@torch.inference_mode()
def predict_audio(model, audio, device, window_samples, batch_size=8) -> float:
    """Score a whole recording as the length-weighted mean of its window predictions (normalised units)."""
    starts = list(range(0, max(len(audio) - SAMPLE_RATE, 1), window_samples))
    windows = [to_float(audio[start : start + window_samples]) for start in starts]
    scores, weights = [], []
    for offset in range(0, len(windows), batch_size):
        chunk = windows[offset : offset + batch_size]
        batch, lengths = collate(chunk)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            scores.extend(
                model(batch.to(device), lengths.to(device)).float().cpu().tolist()
            )
        weights.extend(len(window) for window in chunk)
    return float(np.average(scores, weights=weights))


def predict_clips(
    model, clips, device, window_samples, label_mean, label_std
) -> list[float]:
    model.eval()
    return [
        predict_audio(model, cached_audio(clip, mmap=True), device, window_samples)
        * label_std
        + label_mean
        for clip in clips
    ]


def train(train_clips, args, device, val_clips=None):
    """Train one model; return it with the label statistics it was trained on."""
    speaker_bands = np.array(list({c.speaker: c.band for c in train_clips}.values()))
    label_mean, label_std = float(speaker_bands.mean()), float(speaker_bands.std())
    crop = int(args.crop_seconds * SAMPLE_RATE)

    model = BandScorer().to(device)
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    head_params = list(model.head.parameters()) + [model.layer_weights]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )

    loader = DataLoader(
        CropDataset(train_clips, crop, label_mean, label_std),
        batch_size=args.batch_size,
        sampler=balanced_sampler(train_clips),
        collate_fn=train_collate,
        num_workers=0,
    )
    steps = args.epochs * math.ceil(len(loader) / args.accumulate)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    loss_fn = nn.SmoothL1Loss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total, count = time.time(), 0.0, 0
        for step, (audio, lengths, labels) in enumerate(loader, 1):
            audio, lengths, labels = (
                audio.to(device),
                lengths.to(device),
                labels.to(device),
            )
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                predictions = model(audio, lengths)
            loss = loss_fn(predictions.float(), labels)
            (loss / args.accumulate).backward()
            if step % args.accumulate == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total += loss.item() * len(labels)
            count += len(labels)

        message = f"  epoch {epoch}/{args.epochs}  loss {total / count:.4f}  {time.time() - started:.0f}s"
        if val_clips:
            window = int(args.crop_seconds * SAMPLE_RATE)
            preds = predict_clips(
                model, val_clips, device, window, label_mean, label_std
            )
            truth = {c.speaker: c.band for c in val_clips}
            metrics = evaluate(truth, speaker_scores(val_clips, preds))
            message += f"  val MAE {metrics['mae']:.3f}"
        print(message, flush=True)

    return model, label_mean, label_std


def run_cv(clips, args, device) -> None:
    folds = speaker_folds(clips, args.folds, args.seed)
    truth = {clip.speaker: clip.band for clip in clips}
    window = int(args.crop_seconds * SAMPLE_RATE)
    predictions: dict[str, float] = {}
    for fold in range(args.folds):
        train_clips = [c for c in clips if folds[c.speaker] != fold]
        val_clips = [c for c in clips if folds[c.speaker] == fold]
        print(
            f"\nFold {fold + 1}/{args.folds}: {len({c.speaker for c in val_clips})} held-out speakers"
        )
        model, mean, std = train(train_clips, args, device, val_clips)
        clip_preds = predict_clips(model, val_clips, device, window, mean, std)
        predictions.update(speaker_scores(val_clips, clip_preds))
        del model
        torch.cuda.empty_cache()

    metrics = evaluate(truth, predictions)
    print(
        f"\n{args.folds}-fold cross-validation by speaker (final epoch, speaker-level scores)"
    )
    print(format_metrics("predict training mean", mean_baseline(clips, folds)))
    print(format_metrics("fine-tuned wav2vec2", metrics))
    SCORER_DIR.mkdir(parents=True, exist_ok=True)
    rows = {
        s: {"true": truth[s], "predicted": round(predictions[s], 3)}
        for s in sorted(truth)
    }
    (SCORER_DIR / "finetuned_cv.json").write_text(
        json.dumps({"args": vars(args), "metrics": metrics, "speakers": rows}, indent=2)
    )
    print(f"Saved per-speaker predictions to {SCORER_DIR / 'finetuned_cv.json'}")


def run_full(clips, args, device) -> None:
    print(f"\nTraining on all {len({c.speaker for c in clips})} speakers")
    model, mean, std = train(clips, args, device)
    FINETUNED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), FINETUNED_DIR / "model.pt")
    config = {
        "base_model": BASE_MODEL,
        "label_mean": mean,
        "label_std": std,
        "window_seconds": args.crop_seconds,
        "args": vars(args),
    }
    (FINETUNED_DIR / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved fine-tuned model to {FINETUNED_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true", help="cross-validate by speaker")
    mode.add_argument(
        "--full", action="store_true", help="train on every speaker and save"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--accumulate", type=int, default=2, help="gradient accumulation steps"
    )
    parser.add_argument("--crop-seconds", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=3e-5, help="encoder learning rate")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = discover_clips()
    print(
        f"{len(clips)} answer clips from {len({c.speaker for c in clips})} speakers, device {device}"
    )
    prepare_cache(clips)

    if args.cv:
        run_cv(clips, args, device)
    else:
        run_full(clips, args, device)


if __name__ == "__main__":
    main()
