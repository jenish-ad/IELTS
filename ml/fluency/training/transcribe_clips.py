"""Parakeet words for every answer clip under datasets/speaking -> a JSON Lines file for calibrate.py.

Runs in the parakeet module's environment (this module never imports parakeet itself):

    cd ml/parakeet
    uv run python ../fluency/training/transcribe_clips.py --root ../../datasets/speaking \\
        --out ../../data/fluency/transcripts.jsonl

One line per clip: ``{"clip", "band", "part", "words", "text"}``; ``band`` comes from the candidate folder
name (``band-6-5-...``), ``part`` is 2 for cue-card answers, else unknown. Resumable: clips already in
``--out`` are skipped. Highest bands go first, since they are the fewest.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess

import numpy as np
import parakeet


def band_of(path: str) -> float:
    major, minor = re.search(r"band-(\d+)-(\d+)", path).groups()
    return float(f"{major}.{minor}")


def load_audio(path: str) -> np.ndarray:
    raw = subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-nostdin", "-i", path, "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, help="datasets/speaking")
    parser.add_argument("--out", required=True, help="JSON Lines file to write (appended to)")
    args = parser.parse_args()

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(line)["clip"] for line in f if line.strip()}
    clips = glob.glob(os.path.join(args.root, "band-*", "clips", "*-answer.wav"))
    clips.sort(key=lambda p: (-band_of(p), p))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    parakeet.load_models()
    with open(args.out, "a", encoding="utf-8") as f:
        for i, path in enumerate(clips):
            clip = os.path.relpath(path, args.root).replace("\\", "/")
            if clip in done:
                continue
            result = parakeet.analyze(load_audio(path))
            f.write(json.dumps({"clip": clip, "band": band_of(clip), "part": 2 if "cue-card" in clip else None,
                                "words": result["words"], "text": result["text"]}) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(clips)}", flush=True)


if __name__ == "__main__":
    main()
