"""Check the fluency features and anchors against band-labelled IELTS answers.

Input: a JSON Lines file with one answer per line, ``{"clip", "band", "part", "words"}``, where ``clip`` is
the audio path relative to ``--audio-root`` and ``words`` are Parakeet's words (``word``, ``start``,
``end``). Produce it with the parakeet module, for example over ``datasets/speaking/band-*/clips/*-answer.wav``.

Output, in ``--out``:

- ``features.csv``: every answer's features, sub-scores and score;
- ``report.txt``: per band, the median of every feature over candidates; the Spearman correlation of every
  feature, sub-score and the score with the band, over candidates. A candidate's value is the mean over
  their answers of at least ``--min-seconds``, weighted by answer length, so short Part 1 answers count
  less and candidates with many answers do not count more.

    uv run python training/calibrate.py --transcripts ../../data/fluency/transcripts.jsonl \\
        --audio-root ../../datasets/speaking --out ../../data/fluency/calibration
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np

from fluency import analyze, scoring

FEATURES = list(scoring.FEATURES) + ["speech_rate", "boundary_pauses_per_minute", "part2_coverage"]


def load_audio(path: str) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg is not installed")
    raw = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000",
                          "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def candidate_of(clip: str) -> str:
    return clip.split("/")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcripts", required=True, help="JSON Lines: clip, band, part, words")
    parser.add_argument("--audio-root", required=True, help="folder the clip paths are relative to")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--min-seconds", type=float, default=8.0, help="leave out shorter answers")
    parser.add_argument("--limit", type=int, default=None, help="only the first N answers (a quick look)")
    args = parser.parse_args()

    with open(args.transcripts, encoding="utf-8") as f:
        answers = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        answers = answers[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for i, answer in enumerate(answers):
        waveform = load_audio(os.path.join(args.audio_root, answer["clip"]))
        result = analyze(waveform, answer["words"], part=answer.get("part"))
        row = {"clip": answer["clip"], "candidate": candidate_of(answer["clip"]), "band": answer["band"],
               "part": answer.get("part"), "reliable": result["reliable"], "score": result["score"]}
        row.update({k: v for k, v in result["features"].items()})
        row.update({f"sub_{k}": v for k, v in result["subscores"].items()})
        rows.append(row)
        if i % 100 == 0:
            print(f"{i}/{len(answers)}", flush=True)

    columns = sorted({k for row in rows for k in row}, key=lambda k: (k not in ("clip", "candidate", "band"), k))
    with open(os.path.join(args.out, "features.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # One value per candidate: the mean over their answers, weighted by answer length.
    by_candidate = defaultdict(list)
    for row in rows:
        if row["score"] is not None and row.get("answer_seconds", 0) >= args.min_seconds:
            by_candidate[row["candidate"]].append(row)
    measures = FEATURES + [f"sub_{k}" for k in scoring.FEATURES] + ["score"]
    candidates = []
    for name, items in by_candidate.items():
        values = {}
        for m in measures:
            pairs = [(r[m], r["answer_seconds"]) for r in items if r.get(m) is not None]
            values[m] = float(np.average([v for v, _ in pairs], weights=[w for _, w in pairs])) if pairs else np.nan
        candidates.append({"candidate": name, "band": items[0]["band"], "answers": len(items), **values})

    used = sum(len(items) for items in by_candidate.values())
    lines = [f"{len(rows)} answers, {used} of at least {args.min_seconds:g} s, {len(candidates)} candidates", ""]
    bands = sorted({c["band"] for c in candidates})
    lines.append("Median per band (over candidates)")
    lines.append(f"{'measure':34s}" + "".join(f"{b:>8.1f}" for b in bands) + f"{'rho':>8s}")
    counts = [sum(c["band"] == b for c in candidates) for b in bands]
    lines.append(f"{'candidates':34s}" + "".join(f"{n:>8d}" for n in counts))
    for m in measures:
        medians = [np.nanmedian([c[m] for c in candidates if c["band"] == b]) for b in bands]
        rho = spearman([c[m] for c in candidates], [c["band"] for c in candidates])
        lines.append(f"{m:34s}" + "".join(f"{v:>8.3f}" for v in medians) + f"{rho:>8.3f}")
    report = "\n".join(lines)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
