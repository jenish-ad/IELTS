"""Helpers shared by the training scripts. Nothing here imports an ML module."""

import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SPEAKING_DIR = REPO_ROOT / "datasets" / "speaking"
DATA_DIR = REPO_ROOT / "data" / "band"
TRANSCRIPTS = REPO_ROOT / "data" / "fluency" / "transcripts.jsonl"
FLUENCY_FEATURES = REPO_ROOT / "data" / "fluency" / "calibration" / "features.csv"


def band_of(path: str) -> float:
    major, minor = re.search(r"band-(\d+)-(\d+)", path).groups()
    return float(f"{major}.{minor}")


def candidate_of(clip: str) -> str:
    return clip.replace("\\", "/").split("/")[0]


def seconds_of(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


def load_audio(path: Path) -> np.ndarray:
    """16 kHz mono float32: read directly when the WAV already is 16 kHz mono 16-bit, else through ffmpeg."""
    with wave.open(str(path), "rb") as f:
        if f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2:
            return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    raw = subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Put the root .env's variables into the environment, without overriding ones already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)
