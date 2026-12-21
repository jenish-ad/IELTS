"""Join the per-answer results of the other modules into one training file for train.py.

    cd ml/band
    uv run python training/build_dataset.py

Inputs (all made beforehand, in the other modules' environments):

- ``data/fluency/transcripts.jsonl``: Parakeet words and text per clip (``ml/fluency/training/transcribe_clips.py``);
- ``data/fluency/calibration/features.csv``: fluency features per clip (``ml/fluency/training/calibrate.py``);
- ``data/band/pronunciation.jsonl``: ``extract_pronunciation.py``;
- ``data/band/language.jsonl``: ``extract_language.py``.

Output, in ``data/band/``:

- ``answers.jsonl``: one line per answer, in the shape :func:`band.features.test_features` reads
  (``candidate``, ``band``, ``clip``, ``part``, ``seconds``, ``text``, ``pronunciation``, ``fluency``, ``language``);
- ``candidates.csv``: every candidate's features over all their answers, to look at.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, FLUENCY_FEATURES, SPEAKING_DIR, TRANSCRIPTS, band_of, candidate_of, read_jsonl, seconds_of

from band.features import FEATURES, FLUENCY, test_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcripts", default=str(TRANSCRIPTS))
    parser.add_argument("--fluency", default=str(FLUENCY_FEATURES), help="calibrate.py's features.csv")
    parser.add_argument("--pronunciation", default=str(DATA_DIR / "pronunciation.jsonl"))
    parser.add_argument("--language", default=str(DATA_DIR / "language.jsonl"))
    parser.add_argument("--out", default=str(DATA_DIR))
    args = parser.parse_args()

    fluency = {}
    with open(args.fluency, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fluency[row["clip"]] = row
    pronunciation = {row["clip"]: row for row in read_jsonl(args.pronunciation)}
    lang_path = Path(args.language)  # language.jsonl and the shards of extract_language.py --shard, language.<i>.jsonl
    language = {row["clip"]: row for path in sorted(lang_path.parent.glob(lang_path.stem + "*" + lang_path.suffix))
                for row in read_jsonl(path)}

    answers = []
    for item in read_jsonl(args.transcripts):
        clip = item["clip"]
        flu = fluency.get(clip)
        if flu is None:
            continue
        features = {name: float(flu[name]) if flu.get(name) not in (None, "") else None for name in FLUENCY}
        answers.append({
            "candidate": candidate_of(clip),
            "band": band_of(clip),
            "clip": clip,
            "part": 2 if "cue-card" in clip else None,
            "seconds": float(flu["answer_seconds"]) if flu.get("answer_seconds") else seconds_of(SPEAKING_DIR / clip),
            "text": item.get("text", ""),
            "pronunciation": pronunciation.get(clip),
            "fluency": {"features": features} if flu.get("score") not in (None, "") else None,
            "language": language.get(clip),
        })

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "answers.jsonl"), "w", encoding="utf-8") as f:
        for answer in answers:
            f.write(json.dumps(answer) + "\n")

    by_candidate = defaultdict(list)
    for answer in answers:
        by_candidate[answer["candidate"]].append(answer)
    with open(os.path.join(args.out, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate", "band", "answers", *FEATURES])
        writer.writeheader()
        for name, items in sorted(by_candidate.items()):
            writer.writerow({"candidate": name, "band": items[0]["band"], "answers": len(items), **test_features(items)})

    long = [a for a in answers if a["seconds"] >= 8]
    print(f"{len(answers)} answers ({len(long)} of 8 s or more), {len(by_candidate)} candidates")
    print(f"with pronunciation: {sum(a['pronunciation'] is not None for a in long)}/{len(long)}, "
          f"with language: {sum(a['language'] is not None for a in long)}/{len(long)}")


if __name__ == "__main__":
    main()
