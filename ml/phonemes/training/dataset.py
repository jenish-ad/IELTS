# Modified for this project, 2026.
# Copyright (c) 2025-2026 Jean-François Lépine. AGPL-3.0-or-later: see LICENSE and NOTICE.
"""speechocean762: download and caching.

    uv run --extra training python training/dataset.py --split all

The dataset (parquet, with audio; Zhang et al., 2021, CC BY 4.0) is downloaded from the
Hugging Face Hub (``mispeech/speechocean762``) into ``data/phonemes/raw/``. What the
training scripts compute from it (posteriors, hidden states, feature tables) goes to
``data/phonemes/processed/``. ``$PHONEMES_DATA_DIR`` moves both (``<dir>/raw``, ``<dir>/processed``).

For a fine-tuned recognizer (``$PHONEMES_PHONE_MODEL``), point ``$PHONEMES_PROCESSED_DIR`` and
``$PHONEMES_WEIGHTS_DIR`` at folders of its own: the cached posteriors and the trained weights
then never mix with those of another recognizer, and the library reads the weights from there.
"""

import argparse
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

# transformers >= 5 fetches "hub kernels" (faster activations) from the Hugging Face Hub on every
# model.train()/model.eval(): a network drop mid-run then kills training at the end of an epoch.
# Every training script imports this module first, so they all run without them.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PHONEMES_DATA_DIR") or REPO_ROOT / "data" / "phonemes")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = Path(os.environ.get("PHONEMES_PROCESSED_DIR") or DATA_DIR / "processed")
#: Where the training scripts write the models the library loads (the shipped weights, unless
#: ``$PHONEMES_WEIGHTS_DIR`` names the weights of another recognizer).
WEIGHTS_DIR = Path(os.environ.get("PHONEMES_WEIGHTS_DIR")
                   or Path(__file__).resolve().parents[1] / "src" / "phonemes" / "weights")

DATASET_REPO = "mispeech/speechocean762"
PARQUET = {"test": "data/test-00000-of-00001.parquet", "train": "data/train-00000-of-00001.parquet"}

# A word is "mispronounced" for the human raters when its accuracy is below this (0-10 scale).
HUMAN_BAD_WORD = 5

logger = logging.getLogger("dataset")


def download(split="test"):
    """Path of the parquet file of ``split``, downloaded on first use."""
    from huggingface_hub import hf_hub_download

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return hf_hub_download(DATASET_REPO, PARQUET[split], repo_type="dataset", local_dir=str(RAW_DIR))


def load_rows(split="test"):
    """Return the list of utterance dicts (audio bytes included) of ``split``."""
    import pyarrow.parquet as pq

    path = download(split)
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row["utt"] = os.path.splitext(row["audio"]["path"])[0]
    return rows


def sample_rows(rows, n, seed=0):
    """Random sample of ``n`` rows, stratified on the human ``total`` score (proportional allocation)."""
    if n >= len(rows):
        return sorted(rows, key=lambda r: r["utt"])
    rng = random.Random(seed)
    by_total = defaultdict(list)
    for row in rows:
        by_total[row["total"]].append(row)
    picked = []
    # Largest-remainder allocation so that the strata sum to exactly n.
    quotas = {t: n * len(g) / len(rows) for t, g in by_total.items()}
    alloc = {t: int(q) for t, q in quotas.items()}
    for t, _ in sorted(quotas.items(), key=lambda kv: kv[1] - int(kv[1]), reverse=True)[: n - sum(alloc.values())]:
        alloc[t] += 1
    for t in sorted(by_total):
        group = sorted(by_total[t], key=lambda r: r["utt"])
        picked.extend(rng.sample(group, alloc[t]))
    return sorted(picked, key=lambda r: r["utt"])


def processed_path(name):
    """Path of ``name`` under the processed cache directory (created on demand)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return str(PROCESSED_DIR / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="all", choices=["train", "test", "all"], help="which split to download")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    for split in (["train", "test"] if args.split == "all" else [args.split]):
        rows = load_rows(split)
        logger.info("%s: %d utterances, %d speakers (%s)", split, len(rows), len({r["speaker"] for r in rows}),
                    download(split))


if __name__ == "__main__":
    main()
