"""speechocean762-style phone labels for the Nepali IELTS answer clips, for ``train_recognizer.py --extra-data``.

Run from ``ml/phonemes`` with the training extra:

    uv run --extra training python training/nepali_labels.py               # every answer clip
    uv run --extra training python training/nepali_labels.py --limit 10    # smoke test: 10 clips

Input: ``datasets/speaking/band-*/`` at the repository root, with the ``*-answer.wav`` clips,
``clips/report.csv`` (where each clip sits in the recording) and the WhisperX
``transcript.json`` (words with times).

Per answer clip:

1. The WhisperX words of the answer are cut at their widest pauses into chunks of at most
   ``--max-seconds``. A chunk with a word the dictionary does not know (names, "IELTS") is
   dropped: its expected phones would be a guess.
2. Every word gets its CMUdict phones (as ``g2p`` reads them) and the chunk is force-aligned
   on the recognizer's posteriors (``--model``, by default the fine-tuned checkpoint in
   ``data/phonemes/recognizer/checkpoint`` when it exists).
3. For each word, every single change from :data:`SUBSTITUTIONS` (sounds Nepali speakers of
   English typically use instead) is scored: CTC likelihood of the word and its two
   neighbours on their aligned frames, with the change against without it. A change is kept
   when it wins by more than ``--margin`` nats, and written as a speechocean762
   ``mispronunciations`` entry, so ``train_recognizer.heard_arpabet`` reads it unchanged.
4. A chunk whose final phones disagree with what the recognizer hears on its own by more
   than ``--max-per`` (phone error rate) is dropped: the transcript is probably wrong there
   (an omitted filler, examiner speech, a misheard word).

These are labels the recognizer chose for itself, constrained to plausible Nepali
realisations, not human annotations. The human score fields (``accuracy``, ``total``,
``phones-accuracy``...) are left null, so ``train_recognizer`` keeps these rows out of its
mispronunciation metrics. Each row also carries ``band`` (the IELTS band of the whole test),
``source``, ``clip`` and ``label_per``.

Output, in ``data/phonemes/raw/nepali/`` (``--out`` moves it):

- ``nepali.parquet``: the rows, speechocean762 schema plus the columns above.
- ``report.json``: why chunks were dropped, how often each change was chosen, PER spread.
"""

import argparse
import csv
import io
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import DATA_DIR, RAW_DIR, REPO_ROOT

logger = logging.getLogger("nepali")

SPEAKING_DIR = REPO_ROOT / "datasets" / "speaking"
DEFAULT_OUT = RAW_DIR / "nepali"
FINE_TUNED = DATA_DIR / "recognizer" / "checkpoint"
SR = 16000

#: Sounds Nepali speakers of English typically use for an English phone (ARPAbet, stress
#: dropped). Nepali has one labial approximant for v/w, no /f/ (aspirated p instead), no
#: /z/ or /ʒ/ (dʒ), dental stops for th, a single sibilant, and no tense/lax vowel pairs.
SUBSTITUTIONS = {
    "V": ("B", "W"),
    "W": ("V", "B"),
    "F": ("P",),
    "Z": ("JH", "S"),
    "ZH": ("JH", "SH"),
    "TH": ("T",),
    "DH": ("D",),
    "SH": ("S",),
    "S": ("SH",),
    "AE": ("EH",),
    "AH": ("AA",),
    "AO": ("OW", "AA"),
    "EY": ("EH",),
    "IY": ("IH",),
    "IH": ("IY",),
    "UW": ("UH",),
    "UH": ("UW",),
}
#: Word-final consonants that may be dropped after another consonant ("bes(t)", "ol(d)").
FINAL_DELETABLE = {"T", "D"}

#: Frames added on each side of the scoring window of a word (as the GOP perturbation does).
MARGIN_FRAMES = 5
#: Seconds of audio kept around a chunk's first and last word, when the neighbouring words allow.
PAD_SECONDS = 0.15
#: Slack (seconds) on the clip's transcript bounds when picking its words.
BOUND_SLACK = 0.05


# ---------------------------------------------------------------------------
# Words and expected phones
# ---------------------------------------------------------------------------

def spoken_words(token):
    """The words a ``g2p`` token is read as: digit strings spelled out, anything else as is."""
    from phonemes import g2p

    if not token.isdigit():
        return [token]
    if len(token) <= 9 and not (len(token) > 1 and token[0] == "0"):
        return g2p.number_words(int(token))
    return [g2p.number_words(int(d))[0] for d in token]


def word_arpabet(word):
    """CMUdict ARPAbet (with stress) of a lower-case word, or ``None`` when ``g2p`` would only guess it."""
    from phonemes import g2p

    lexicon = g2p._lexicon("en")
    symbols = g2p._suffixed(word, lexicon) or g2p._suffixed(word.replace("'", ""), lexicon) \
        or g2p._compound(word, lexicon)
    return tuple(symbols) if symbols else None


def canonical_words(whisper_words):
    """``(words, guessed)``: ``[(WORD, arpabet)]`` of a run of WhisperX words, and the words with no dictionary entry."""
    from phonemes import g2p

    words, guessed = [], []
    for w in whisper_words:
        for token in g2p.words_of(w["word"]):
            for spoken in spoken_words(token):
                symbols = word_arpabet(spoken)
                if symbols is None:
                    guessed.append(spoken)
                else:
                    words.append((spoken.upper(), symbols))
    return words, guessed


def variants(arpabet):
    """Single-phone changes of a word worth testing, as speechocean762 ``mispronunciations`` entries."""
    out = []
    for index, symbol in enumerate(arpabet):
        base = symbol.rstrip("012")
        for pronounced in SUBSTITUTIONS.get(base, ()):
            out.append({"canonical-phone": base, "index": index, "pronounced-phone": pronounced})
    if len(arpabet) >= 2 and arpabet[-1] in FINAL_DELETABLE and not arpabet[-2][-1].isdigit():
        out.append({"canonical-phone": arpabet[-1], "index": len(arpabet) - 1, "pronounced-phone": "<DEL>"})
    return out


def label_groups(arpabet, vocab):
    """Recognizer token-id groups of a word's ARPAbet (one group per CTC label), or ``None``."""
    from phonemes import g2p, gop

    try:
        ipa = g2p.arpabet_to_phones(arpabet)
    except KeyError:
        return None
    groups = []
    for phone in ipa:
        ids = gop._label_ids(phone, vocab, "en")
        if not ids:
            return None
        groups.extend(ids)
    return tuple(groups)


# ---------------------------------------------------------------------------
# Choosing what was said
# ---------------------------------------------------------------------------

class _Posteriors:
    """Log posteriors of a chunk, reduced on demand to one column per token-id group (log-sum-exp)."""

    def __init__(self, log_posteriors, blank):
        self.lp = np.asarray(log_posteriors, dtype=np.float32)
        self.blank = blank
        self._columns = {}

    def column(self, group):
        if group not in self._columns:
            block = self.lp[:, list(group)]
            m = block.max(axis=1)
            self._columns[group] = m + np.log(np.exp(block - m[:, None]).sum(axis=1))
        return self._columns[group]

    def matrix(self, sequence, start, end):
        """``(matrix, labels)`` over frames ``start:end``: blank in column 0, one column per distinct group.

        Identical groups share a column, so CTC still needs a blank between two of them in a row.
        """
        distinct = list(dict.fromkeys(sequence))
        m = np.empty((end - start, len(distinct) + 1), dtype=np.float32)
        m[:, 0] = self.lp[start:end, self.blank]
        for j, group in enumerate(distinct, 1):
            m[:, j] = self.column(group)[start:end]
        position = {group: j for j, group in enumerate(distinct, 1)}
        return m, [position[g] for g in sequence]


def label_chunk(log_posteriors, vocab, words, margin, blank=0):
    """What was said in a chunk: ``(word entries, trials)``, or ``None`` when it cannot be aligned.

    ``words`` is ``[(WORD, arpabet)]``. A word entry is a speechocean762 word (``text``,
    ``phones``, ``mispronunciations``; human scores null). ``trials`` lists
    ``(canonical, pronounced, kept)`` for every change scored, for the report.
    """
    from phonemes import alignment
    from train_recognizer import heard_arpabet

    post = _Posteriors(log_posteriors, blank)
    n_frames = len(post.lp)
    canon = [label_groups(a, vocab) for _, a in words]
    if not words or any(not c for c in canon):
        return None
    m, labels = post.matrix([g for c in canon for g in c], 0, n_frames)
    if not alignment.fits(n_frames, labels):
        return None
    spans, _ = alignment.forced_align(m, labels, blank=0)
    bounds, k = [], 0
    for c in canon:
        bounds.append((spans[k][0], spans[k + len(c) - 1][1]))
        k += len(c)

    def heard_groups(arpabet, changes):
        heard = heard_arpabet({"phones": list(arpabet), "mispronunciations": changes})
        return label_groups(heard, vocab) if heard is not None else None

    entries, trials = [], []
    for w, (text, arpabet) in enumerate(words):
        left = canon[w - 1] if w else ()
        right = canon[w + 1] if w + 1 < len(words) else ()
        start = max(0, bounds[max(0, w - 1)][0] - MARGIN_FRAMES)
        end = min(n_frames, bounds[min(len(words) - 1, w + 1)][1] + MARGIN_FRAMES)

        def score(groups):
            mat, seq = post.matrix(left + groups + right, start, end)
            return alignment.log_likelihood(mat, seq) if alignment.fits(end - start, seq) else -math.inf

        base = score(canon[w])
        best = {}  # phone index -> (gain, change)
        if base > -math.inf:
            for change in variants(arpabet):
                groups = heard_groups(arpabet, [change])
                if groups is None or groups == canon[w]:
                    continue  # the recognizer cannot tell the two apart
                gain = score(groups) - base
                kept = gain > margin
                trials.append((change["canonical-phone"], change["pronounced-phone"], kept))
                if kept and gain > best.get(change["index"], (-math.inf,))[0]:
                    best[change["index"]] = (gain, change)
        chosen = sorted(best.values(), key=lambda gc: -gc[0])
        changes = [c for _, c in chosen]
        if len(changes) > 1:
            # several changes in one word: keep them together only if together they still win
            groups = heard_groups(arpabet, sorted(changes, key=lambda c: c["index"]))
            together = score(groups) - base if groups is not None else -math.inf
            if together < chosen[0][0]:
                changes = changes[:1]
        entries.append({"accuracy": None, "phones": list(arpabet), "phones-accuracy": None, "stress": None,
                        "text": text, "total": None,
                        "mispronunciations": sorted(changes, key=lambda c: c["index"])})
    return entries, trials


# ---------------------------------------------------------------------------
# Clips and chunks
# ---------------------------------------------------------------------------

def chunk_words(words, max_seconds, min_seconds):
    """Cut WhisperX words (``start``, ``end``) at their widest pauses into runs of at most ``max_seconds``.

    A run shorter than ``min_seconds`` joins the neighbour it is closest to when the two fit.
    """
    def length(run):
        return run[-1]["end"] - run[0]["start"]

    def cut(run):
        if len(run) == 1 or length(run) <= max_seconds:
            return [run]
        widest = max(range(1, len(run)), key=lambda i: run[i]["start"] - run[i - 1]["end"])
        return cut(run[:widest]) + cut(run[widest:])

    runs = cut(list(words)) if words else []
    while len(runs) > 1:
        candidates = []
        for i, run in enumerate(runs):
            if length(run) >= min_seconds:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(runs):
                    a, b = runs[min(i, j)], runs[max(i, j)]
                    if b[-1]["end"] - a[0]["start"] <= max_seconds:
                        candidates.append((b[0]["start"] - a[-1]["end"], min(i, j)))
        if not candidates:
            break
        _, i = min(candidates)
        runs[i:i + 2] = [runs[i] + runs[i + 1]]
    return runs


def chunk_bounds(run, before, after, clip_start, clip_end):
    """``(start, end)`` seconds of a run of words, padded without reaching into the neighbouring words."""
    start = run[0]["start"] - PAD_SECONDS
    if before is not None:
        start = max(start, (before["end"] + run[0]["start"]) / 2)
    end = run[-1]["end"] + PAD_SECONDS
    if after is not None:
        end = min(end, (run[-1]["end"] + after["start"]) / 2)
    return max(start, clip_start), min(end, clip_end)


def parse_folder(name):
    """``(band, video id)`` of a ``band-<whole>-<half>-<id>`` folder, or ``None``."""
    m = re.match(r"band-(\d)-(\d)-(.+)$", name)
    return (float(f"{m[1]}.{m[2]}"), m[3]) if m else None


def answer_clips(folder):
    """``[(clip path, row of clips/report.csv)]`` of the answer clips of a test, in order."""
    with open(folder / "clips" / "report.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["clip"].endswith("-answer.wav")]
    return [(folder / "clips" / r["clip"], r) for r in rows]


def transcript_words(folder):
    """Timed WhisperX words of a test, in order."""
    with open(folder / "transcript.json", encoding="utf-8") as f:
        segments = json.load(f)["segments"]
    return [w for s in segments for w in s["words"] if "start" in w and "end" in w]


def wav_bytes(waveform):
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.clip(waveform, -1, 1), SR, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    from phonemes import audio, phones
    from train_recognizer import phone_error_rate, target_ids

    vocab = phones.phone_vocab()
    blank = vocab.index("<pad>")
    folders = [f for f in sorted(SPEAKING_DIR.glob("band-*")) if parse_folder(f.name)]
    if not folders:
        raise SystemExit(f"no band-* folder in {SPEAKING_DIR}")
    clips = [(folder, path, row) for folder in folders for path, row in answer_clips(folder)]
    if args.limit:
        step = max(1, len(clips) // args.limit)  # spread over the tests, not the first one only
        clips = clips[::step][:args.limit]
    logger.info("%d answer clips from %d tests, labels from %s", len(clips), len({c[0] for c in clips}),
                phones.PHONE_MODEL_NAME)

    rows, dropped, guessed_words, trials, pers = [], Counter(), Counter(), Counter(), []
    kept_seconds, total_seconds, chunks_seen = Counter(), 0.0, 0
    words_cache, t0 = {}, time.time()
    for n, (folder, path, row) in enumerate(clips, 1):
        band, video = parse_folder(folder.name)
        if folder not in words_cache:
            words_cache.clear()
            words_cache[folder] = transcript_words(folder)
        clip_start, clip_end = float(row["clip_start_s"]), float(row["clip_end_s"])
        t_start, t_end = float(row["transcript_start_s"]), float(row["transcript_end_s"])
        answer = [w for w in words_cache[folder]
                  if w["start"] >= t_start - BOUND_SLACK and w["end"] <= t_end + BOUND_SLACK]
        if not answer:
            dropped["no_words"] += 1
            continue
        waveform = audio.load(str(path))
        runs = chunk_words(answer, args.max_seconds, args.min_seconds)
        for k, run_ in enumerate(runs):
            chunks_seen += 1
            before = runs[k - 1][-1] if k else None
            after = runs[k + 1][0] if k + 1 < len(runs) else None
            start_s, end_s = chunk_bounds(run_, before, after, clip_start, clip_end)
            seconds = end_s - start_s
            total_seconds += seconds
            if seconds < args.min_seconds or seconds > args.max_seconds * 1.5:
                dropped["length"] += 1
                continue
            words, guessed = canonical_words(run_)
            if guessed:
                dropped["unknown_word"] += 1
                guessed_words.update(guessed)
                continue
            if len(words) < 2:
                dropped["too_few_words"] += 1
                continue
            a, b = round((start_s - clip_start) * SR), round((end_s - clip_start) * SR)
            segment = waveform[max(0, a):min(len(waveform), b)]
            log_posteriors = phones.phone_log_posteriors(segment)
            labelled = label_chunk(log_posteriors, vocab, words, args.margin, blank)
            if labelled is None:
                dropped["no_alignment"] += 1
                continue
            entries, chunk_trials = labelled
            target = target_ids(entries, vocab)
            if target is None:
                dropped["no_target"] += 1
                continue
            heard = phones.decode_ctc(log_posteriors, vocab, blank, normalize=False).phones
            edits, ref = phone_error_rate(heard, [vocab[t] for t in target])
            per = edits / max(1, ref)
            pers.append(per)
            if per > args.max_per:
                dropped["per_too_high"] += 1
                continue
            trials.update(chunk_trials)
            # clip names repeat across tests of the same band ("band-6-0-01-full-name"): prefix the video id
            utt = f"{video}_{path.stem.removesuffix('-answer')}_{k:02d}"
            rows.append({
                "accuracy": None, "completeness": None, "fluency": None, "prosodic": None, "total": None,
                "text": " ".join(text for text, _ in words), "words": entries,
                "speaker": video, "gender": None, "age": None,
                "audio": {"bytes": wav_bytes(segment), "path": f"{utt}.wav"},
                "band": band, "source": "nepali-auto", "clip": path.name,
                "clip_start_s": round(start_s - clip_start, 3), "clip_end_s": round(end_s - clip_start, 3),
                "label_per": round(per, 4),
            })
            kept_seconds[band] += len(segment) / SR
        if n % 50 == 0 or n == len(clips):
            logger.info("%d/%d clips: %d chunks kept of %d (%.0fs)", n, len(clips), len(rows), chunks_seen,
                        time.time() - t0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(rows, out / "nepali.parquet")
    report = build_report(args, phones.PHONE_MODEL_NAME, clips, chunks_seen, rows, dropped, guessed_words, trials,
                          pers, kept_seconds, total_seconds)
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    logger.info("kept %d chunks (%.1f h of %.1f h), wrote %s and report.json", len(rows),
                sum(kept_seconds.values()) / 3600, total_seconds / 3600, out / "nepali.parquet")
    for line in report["changes"][:12]:
        logger.info("  %-12s chosen %4d of %5d tried (%.1f %%)", line["change"], line["chosen"], line["tried"],
                    100 * line["rate"])


def write_rows(rows, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    os.replace(tmp, path)


def build_report(args, model, clips, chunks_seen, rows, dropped, guessed_words, trials, pers, kept_seconds,
                 total_seconds):
    tried, chosen = Counter(), Counter()
    for (canonical, pronounced, kept), count in trials.items():
        tried[f"{canonical}->{pronounced}"] += count
        if kept:
            chosen[f"{canonical}->{pronounced}"] += count
    changes = sorted(({"change": c, "chosen": chosen[c], "tried": tried[c], "rate": round(chosen[c] / tried[c], 4)}
                      for c in tried), key=lambda line: -line["chosen"])
    pers = np.array(pers) if pers else np.zeros(0)
    return {
        "model": str(model),
        "settings": {"margin": args.margin, "max_per": args.max_per, "max_seconds": args.max_seconds,
                     "min_seconds": args.min_seconds, "limit": args.limit},
        "clips": len(clips),
        "chunks": chunks_seen,
        "kept": len(rows),
        "hours": {"kept": round(sum(kept_seconds.values()) / 3600, 2), "chunked": round(total_seconds / 3600, 2)},
        "kept_hours_by_band": {str(b): round(s / 3600, 2) for b, s in sorted(kept_seconds.items())},
        "dropped": dict(dropped),
        "unknown_words": dict(guessed_words.most_common(40)),
        "words_changed": sum(1 for r in rows for w in r["words"] if w["mispronunciations"]),
        "words": sum(len(r["words"]) for r in rows),
        "changes": changes,
        # share of aligned chunks that --max-per would keep at other values
        "kept_at_max_per": {f"{t:.2f}": round(float((pers <= t).mean()), 3) if len(pers) else None
                            for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)},
        "per_quantiles": {f"{q:.2f}": round(float(np.quantile(pers, q)), 3) if len(pers) else None
                          for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--model", help="recognizer that chooses the labels (default: $PHONEMES_PHONE_MODEL, else "
                                        f"{FINE_TUNED} when it exists, else the original recognizer)")
    parser.add_argument("--margin", type=float, default=2.0,
                        help="nats a change must win by over the dictionary phones (default 2.0)")
    parser.add_argument("--max-per", type=float, default=0.35,
                        help="drop chunks whose labels disagree more than this with free decoding (default 0.35)")
    parser.add_argument("--max-seconds", type=float, default=10.0, help="longest chunk (default 10)")
    parser.add_argument("--min-seconds", type=float, default=1.0, help="shortest chunk (default 1)")
    parser.add_argument("--limit", type=int, help="label only this many answer clips, spread over the tests")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    logger.setLevel(logging.INFO)
    # phonemes.phones reads the model name when it is first imported
    if args.model:
        os.environ["PHONEMES_PHONE_MODEL"] = args.model
    elif not os.environ.get("PHONEMES_PHONE_MODEL") and FINE_TUNED.exists():
        os.environ["PHONEMES_PHONE_MODEL"] = str(FINE_TUNED)
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    run(args)


if __name__ == "__main__":
    main()
