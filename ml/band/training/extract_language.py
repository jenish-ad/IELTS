"""Gemini vocabulary and grammar scores of every IELTS answer clip, for build_dataset.py.

Runs in an environment with the language module (this module never imports it itself), e.g. the server's:

    cd server
    uv run python ../ml/band/training/extract_language.py

Every answer of at least ``--min-seconds`` is graded from its Parakeet transcript
(``data/fluency/transcripts.jsonl``), with the examiner's question from the candidate's ``turns.csv`` and
WhisperX ``transcript.json``, as the server grades a speaking-test answer. Needs ``GEMINI_API_KEY`` (read from
the root ``.env`` when not set) and costs one Gemini call per answer (about a thousand). ``GEMINI_API_KEY_2``,
``_3``, ... are used too: when one key's quota runs out, grading goes on with the next.

Alternatively, with ``--shard i/n`` and ``--key-env``, n processes with one API key each share the answers; each writes
``language.<i>.jsonl``, and build_dataset.py reads them all.

Output: ``data/band/language.jsonl``, one line per clip: ``clip``, ``question``, ``vocabulary`` and
``grammar`` (``score`` only), ``model``. Resumable: clips already written are skipped; failures are
retried with back-off, then left for the next run.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, SPEAKING_DIR, TRANSCRIPTS, load_dotenv, read_jsonl, seconds_of


def split_segments(segments: list[dict], splits_csv: Path) -> list[str]:
    """The segment texts after the splits of ``segment_splits.csv`` (turns.csv counts segments after them)."""
    cuts: dict[int, list[int]] = {}
    if splits_csv.exists():
        with open(splits_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cuts.setdefault(int(row["segment"]), []).append(int(row["split_before_word"]))
    texts = []
    for i, segment in enumerate(segments):
        if i not in cuts:
            texts.append(segment["text"].strip())
            continue
        words = [w["word"] for w in segment.get("words", [])]
        bounds = [0] + sorted(cuts[i]) + [len(words)]
        texts.extend(" ".join(words[a:b]).strip() for a, b in zip(bounds, bounds[1:]))
    return texts


def questions(root: Path) -> dict[str, str]:
    """``{clip path: examiner question}`` from every candidate's turns.csv and transcript.json."""
    out = {}
    for folder in sorted(root.glob("band-*")):
        turns, transcript = folder / "turns.csv", folder / "transcript.json"
        if not turns.exists() or not transcript.exists():
            continue
        segments = split_segments(json.loads(transcript.read_text(encoding="utf-8"))["segments"],
                                  folder / "segment_splits.csv")
        with open(turns, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    first, last = int(row["question_first"]), int(row["question_last"])
                except (TypeError, ValueError):
                    continue
                text = " ".join(segments[first:last + 1]).strip()
                if text:
                    out[f"{folder.name}/clips/{row['id']}-answer.wav"] = text
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcripts", default=str(TRANSCRIPTS))
    parser.add_argument("--root", default=str(SPEAKING_DIR), help="datasets/speaking")
    parser.add_argument("--out", default=str(DATA_DIR / "language.jsonl"))
    parser.add_argument("--min-seconds", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=2, help="parallel Gemini calls")
    parser.add_argument("--rpm", type=float, default=14, help="most calls a minute (Gemini free tier: 15)")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="only N clips (a smoke test)")
    parser.add_argument("--key-env", default=None, help="environment (or .env) variable with the only API key to use; "
                        "default: GEMINI_API_KEY, then GEMINI_API_KEY_2, _3, ... when one's quota runs out")
    parser.add_argument("--shard", default="0/1", help="i/n: grade only every n-th answer, starting at the i-th, "
                        "to run n processes with n keys (each from its own Google Cloud project)")
    args = parser.parse_args()
    shard, shards = (int(v) for v in args.shard.split("/"))

    load_dotenv()
    import language

    root = Path(args.root)
    asked = questions(root)
    # Answers already graded by any run, sharded or not, are skipped.
    out = Path(args.out)
    done = {row["clip"] for path in out.parent.glob(out.stem + "*" + out.suffix) for row in read_jsonl(path)}
    if shards > 1:
        out = out.with_name(f"{out.stem}.{shard}{out.suffix}")
    todo = [a for a in read_jsonl(args.transcripts)
            if (a.get("text") or "").strip() and seconds_of(root / a["clip"]) >= args.min_seconds]
    todo = [a for i, a in enumerate(todo) if i % shards == shard and a["clip"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} answers to grade ({len(done)} done), {sum(a['clip'] in asked for a in todo)} with their question",
          flush=True)
    keys = [os.environ.get(args.key_env)] if args.key_env else language.api_keys_from()
    if not any(keys):
        sys.exit(f"{args.key_env or 'GEMINI_API_KEY'} is not set (in the environment or the root .env)")
    language.load_models(api_key=keys)

    out.parent.mkdir(parents=True, exist_ok=True)
    lock, counter, failed = threading.Lock(), [0], []
    pace, next_call = threading.Lock(), [0.0]

    def wait_turn() -> None:
        """Space the calls 60 / rpm seconds apart, across workers."""
        with pace:
            now = time.monotonic()
            start = max(now, next_call[0])
            next_call[0] = start + 60.0 / args.rpm
        time.sleep(start - now)
    f = open(out, "a", encoding="utf-8")

    def grade(answer: dict) -> None:
        question = asked.get(answer["clip"])
        for attempt in range(args.retries):
            wait_turn()
            try:
                result = language.analyze(answer["text"], question=question)
                break
            except Exception as error:  # rate limits and timeouts: wait and retry
                if attempt == args.retries - 1:
                    with lock:
                        failed.append(answer["clip"])
                        print(f"failed {answer['clip']}: {error}", flush=True)
                    return
                time.sleep(min(60, 10 * 2 ** attempt))
        line = {"clip": answer["clip"], "question": question, "model": result["model"],
                "vocabulary": {"score": result["vocabulary"]["score"]},
                "grammar": {"score": result["grammar"]["score"]}}
        with lock:
            f.write(json.dumps(line) + "\n")
            f.flush()
            counter[0] += 1
            if counter[0] % 50 == 0:
                print(f"{counter[0]}/{len(todo)}", flush=True)

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(grade, todo))
    finally:
        f.close()
    print(f"graded {counter[0]}, failed {len(failed)} (run again to retry them)")


if __name__ == "__main__":
    main()
