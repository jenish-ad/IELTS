"""Pronunciation scores of every IELTS answer clip, for build_dataset.py.

Runs in an environment with the phonemes module (this module never imports it itself), e.g. the server's:

    cd server
    uv run python ../ml/band/training/extract_pronunciation.py

Input: the Parakeet transcripts of ``data/fluency/transcripts.jsonl`` (``ml/fluency/training/transcribe_clips.py``)
and the clips in ``datasets/speaking``. Each answer of at least ``--min-seconds`` is assessed in free mode
with Parakeet's words as its transcript, as the server does.

Output: ``data/band/pronunciation.jsonl``, one line per clip: ``clip``, ``scores``, ``reliable`` and ``words``
(only ``unclear`` per word). Resumable: clips already written are skipped.
"""

import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, SPEAKING_DIR, TRANSCRIPTS, load_audio, read_jsonl, seconds_of


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcripts", default=str(TRANSCRIPTS))
    parser.add_argument("--root", default=str(SPEAKING_DIR), help="datasets/speaking")
    parser.add_argument("--out", default=str(DATA_DIR / "pronunciation.jsonl"))
    parser.add_argument("--min-seconds", type=float, default=8.0)
    parser.add_argument("--device", default=None, help="cpu, cuda ... (default: CUDA when available)")
    parser.add_argument("--limit", type=int, default=None, help="only N clips (a smoke test)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    import phonemes

    done = {row["clip"] for row in read_jsonl(args.out)}
    todo = []
    for answer in read_jsonl(args.transcripts):
        path = os.path.join(args.root, answer["clip"])
        if answer["clip"] in done or not answer["words"] or seconds_of(path) < args.min_seconds:
            continue
        todo.append((answer, path))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} clips to assess ({len(done)} done)", flush=True)

    phonemes.load_models(device=args.device, transcription=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    started = time.time()
    with open(args.out, "a", encoding="utf-8") as f:
        for i, (answer, path) in enumerate(todo, 1):
            transcript = {"text": answer.get("text", ""), "words": answer["words"]}
            try:
                result = phonemes.analyze(load_audio(path), transcript=transcript)
            except Exception as error:  # one bad clip should not stop an hour-long run
                print(f"failed {answer['clip']}: {error}", flush=True)
                continue
            f.write(json.dumps({
                "clip": answer["clip"],
                "scores": result["scores"],
                "reliable": result["reliable"],
                "words": [{"unclear": w["unclear"]} for w in result["words"]],
            }) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                rate = (time.time() - started) / i
                print(f"{i}/{len(todo)}  {rate:.1f} s/clip, {rate * (len(todo) - i) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
