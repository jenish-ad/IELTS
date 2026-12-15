"""Dataset discovery, audio loading, speaker folds, and evaluation metrics."""

import random
import re
import tempfile
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

from ielts_ml.config import ML_DIR, MODEL_ARTIFACTS_DIR
from ielts_ml.services.audio import convert_to_wav

SAMPLE_RATE = 16_000
BASE_MODEL = "facebook/wav2vec2-base"
DATASET_DIR = ML_DIR / "dataset"
CACHE_DIR = MODEL_ARTIFACTS_DIR / "audio_cache"
SCORER_DIR = MODEL_ARTIFACTS_DIR / "band_scorer"
HF_CACHE_DIR = MODEL_ARTIFACTS_DIR / "huggingface"

# Folder names look like band-6-5-<video id>; the label is the band in the name.
_FOLDER_PATTERN = re.compile(r"^band-(\d)-(\d)-.+$")


@dataclass(frozen=True)
class Clip:
    speaker: str
    band: float
    path: Path


def discover_clips(dataset_dir: Path = DATASET_DIR) -> list[Clip]:
    """Return every candidate answer clip in a labelled interview folder."""
    clips = []
    for folder in sorted(dataset_dir.iterdir()):
        match = _FOLDER_PATTERN.match(folder.name) if folder.is_dir() else None
        if match is None:
            continue
        band = int(match[1]) + int(match[2]) / 10
        for wav_path in sorted((folder / "clips").glob("*-answer.wav")):
            clips.append(Clip(folder.name, band, wav_path))
    if not clips:
        raise FileNotFoundError(f"No labelled answer clips found in {dataset_dir}")
    return clips


def read_wav(path: Path) -> np.ndarray:
    """Read a 16-bit PCM WAV as 16 kHz mono float32."""
    with wave.open(str(path), "rb") as reader:
        rate = reader.getframerate()
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        frames = reader.readframes(reader.getnframes())
    if width != 2:
        raise ValueError(f"{path} is not 16-bit PCM")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = AF.resample(torch.from_numpy(audio), rate, SAMPLE_RATE).numpy()
    return audio


def load_audio(path: str | Path) -> np.ndarray:
    """Load any audio file as 16 kHz mono float32, using FFmpeg when it is not a PCM WAV."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            return read_wav(path)
        except (wave.Error, ValueError):
            pass
    with tempfile.TemporaryDirectory() as tmp:
        return read_wav(convert_to_wav(path, Path(tmp) / "audio.wav"))


def cache_path(clip: Clip) -> Path:
    return CACHE_DIR / clip.speaker / f"{clip.path.stem}.npy"


def cached_audio(clip: Clip, mmap: bool = False) -> np.ndarray:
    """Return the clip as 16 kHz mono int16, converting and caching it on first use."""
    target = cache_path(clip)
    if not target.exists():
        audio = read_wav(clip.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.clip(audio * 32767, -32768, 32767).astype(np.int16))
    return np.load(target, mmap_mode="r" if mmap else None)


def to_float(audio: np.ndarray) -> np.ndarray:
    return (
        np.asarray(audio, dtype=np.float32) / 32768.0
        if audio.dtype == np.int16
        else audio
    )


def prepare_cache(clips: list[Clip]) -> None:
    missing = [clip for clip in clips if not cache_path(clip).exists()]
    for index, clip in enumerate(missing, 1):
        cached_audio(clip)
        if index % 100 == 0 or index == len(missing):
            print(f"  converted {index}/{len(missing)} clips to 16 kHz mono")


def speaker_folds(clips: list[Clip], n_folds: int = 5, seed: int = 0) -> dict[str, int]:
    """Assign each speaker to a fold, spreading every band across folds."""
    bands = {clip.speaker: clip.band for clip in clips}
    by_band = defaultdict(list)
    for speaker, band in sorted(bands.items()):
        by_band[band].append(speaker)
    rng = random.Random(seed)
    folds, position = {}, 0
    for band in sorted(by_band):
        speakers = by_band[band]
        rng.shuffle(speakers)
        for speaker in speakers:
            folds[speaker] = position % n_folds
            position += 1
    return folds


def round_band(score: float | np.ndarray) -> float | np.ndarray:
    return np.clip(np.round(np.asarray(score) * 2) / 2, 1.0, 9.0)


def speaker_scores(
    clips: list[Clip], clip_predictions: list[float]
) -> dict[str, float]:
    """Average clip predictions into one score per speaker."""
    grouped = defaultdict(list)
    for clip, prediction in zip(clips, clip_predictions):
        grouped[clip.speaker].append(prediction)
    return {speaker: float(np.mean(values)) for speaker, values in grouped.items()}


def evaluate(truth: dict[str, float], predicted: dict[str, float]) -> dict[str, float]:
    speakers = sorted(truth)
    y = np.array([truth[s] for s in speakers])
    p = np.array([predicted[s] for s in speakers])
    rounded = round_band(p)
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan")
    return {
        "speakers": len(speakers),
        "mae": float(np.mean(np.abs(p - y))),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "exact": float(np.mean(rounded == y)),
        "within_0_5": float(np.mean(np.abs(rounded - y) <= 0.5)),
        "pearson": pearson,
    }


def format_metrics(name: str, metrics: dict[str, float]) -> str:
    return (
        f"{name:<28} MAE {metrics['mae']:.3f}  RMSE {metrics['rmse']:.3f}  "
        f"exact {metrics['exact']:.0%}  within 0.5 {metrics['within_0_5']:.0%}  "
        f"r {metrics['pearson']:.2f}"
    )


def mean_baseline(clips: list[Clip], folds: dict[str, int]) -> dict[str, float]:
    """Predict each held-out speaker as the training speakers' mean band."""
    bands = {clip.speaker: clip.band for clip in clips}
    predictions = {}
    for fold in sorted(set(folds.values())):
        train = [band for speaker, band in bands.items() if folds[speaker] != fold]
        for speaker in bands:
            if folds[speaker] == fold:
                predictions[speaker] = float(np.mean(train))
    return evaluate(bands, predictions)
