"""Fine-tune the phone recognizer (``facebook/wav2vec2-lv-60-espeak-cv-ft``) on speechocean762 with CTC.

Run from ``ml/phonemes`` with the training extra (``uv run --extra training python training/train_recognizer.py ...``):

    python training/train_recognizer.py --fit                    # fine-tune, log every curve, plot them
    python training/train_recognizer.py --fit --limit 60 --epochs 1 --test-limit 40   # smoke test
    python training/train_recognizer.py --plots                  # redraw the curves from the saved logs

The CTC target of an utterance is what the speaker actually said: the canonical phones of
speechocean762 with the annotated mispronunciations applied (substitutions, ``<DEL>``
deletions; ``R*``-style distortions keep their phone). Utterances with an ``<unk>`` sound
have no usable target: they are left out of the CTC loss and the phone error rate, but
still count for mispronunciation detection, which only needs the human phone scores.

The recognizer is large (315 M parameters): only the top ``--train-layers`` transformer
layers and the output head are trained, the rest stays frozen, so that a 6 GB GPU fits it.

Everything goes to ``data/phonemes/recognizer/`` (``--out`` moves it):

- ``checkpoint/``: the best epoch by validation phone error rate. Point the library at it with
  ``$PHONEMES_PHONE_MODEL``. The word model and the scorers were trained on the original
  recognizer: retrain them on the new posteriors before trusting the scores.
- ``history.json``: per-epoch losses, PER, F1, and per-step learning rate and gradient norm.
- ``test_scores.npz``: per-phone mispronunciation scores on the test split, original and fine-tuned.
- ``curves/*.png``: the seven training curves.

Validation is 10 % of the train speakers. The test split is only read at the end.

``--extra-data`` adds rows in the speechocean762 schema to training, such as the Nepali
answer clips labelled by ``nepali_labels.py``:

    python training/train_recognizer.py --fit --extra-data ../../data/phonemes/raw/nepali

Their speakers are split 90/10 too. The held-out tenth is scored on its own (``val_extra_per``,
logged and kept in ``history.json``) and never picks the checkpoint: those labels came from
a recognizer, so the speechocean762 validation PER, against human labels, still decides.
Rows without human phone scores (``phones-accuracy`` null) are left out of the F1/AUC/AP
metrics. With ``--extra-data`` the output goes to ``data/phonemes/recognizer_extra/`` unless
``--out`` says otherwise, so the checkpoint that labelled the extra rows is not overwritten.
"""

import argparse
import io
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import DATA_DIR, load_rows

logger = logging.getLogger("recognizer")

DEFAULT_OUT = DATA_DIR / "recognizer"
DEFAULT_EXTRA_OUT = DATA_DIR / "recognizer_extra"
#: A phone is wrong for the raters below this accuracy (0-2 scale), as in train_word_model.
HUMAN_BAD_PHONE = 2
ARPABET_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


# ---------------------------------------------------------------------------
# Targets: what was actually said
# ---------------------------------------------------------------------------

def heard_arpabet(word):
    """ARPAbet phones (with stress) the speaker said for a speechocean762 ``word``, or ``None`` when unknown.

    Applies the word's ``mispronunciations``: a substituted vowel takes the stress of the
    canonical phone (``ə`` and ``ʌ`` differ by stress alone), ``<DEL>`` drops the phone,
    ``*`` (a distorted phone) is ignored, ``<unk>`` makes the word unusable.
    """
    heard = [[p] for p in word["phones"]]
    for m in word.get("mispronunciations") or []:
        index, pronounced = m["index"], m["pronounced-phone"].strip()
        if not 0 <= index < len(heard):
            return None
        canonical = word["phones"][index]
        if canonical.rstrip("012") != m["canonical-phone"].rstrip("012"):
            return None
        if pronounced == "<unk>":
            return None
        if pronounced == "<DEL>":
            heard[index] = []
            continue
        stress = canonical[-1] if canonical[-1].isdigit() else "1"
        parts = []
        for part in pronounced.replace("*", "").split():
            base = part.rstrip("012")
            if base not in ARPABET_VOWELS and not base.isalpha():
                return None
            parts.append(base + stress if base in ARPABET_VOWELS else base)
        heard[index] = parts
    return [p for parts in heard for p in parts]


def target_ids(words, vocab, lang="en"):
    """Recognizer token ids of what was said in an utterance (list of speechocean762 words), or ``None``."""
    from phonemes import g2p, gop

    ids = []
    for word in words:
        arpabet = heard_arpabet(word)
        if arpabet is None:
            return None
        try:
            ipa = g2p.arpabet_to_phones(arpabet)
        except KeyError:
            return None
        for phone in ipa:
            groups = gop._label_ids(phone, vocab, lang)
            if not groups:
                return None
            ids.extend(group[0] for group in groups)
    return ids or None


def phone_error_rate(predicted, target, lang="en"):
    """Edit distance between two token sequences after the library's normalization, and the target length."""
    from phonemes import phones
    from rapidfuzz.distance import Levenshtein

    hyp, ref = phones.normalize_phones(predicted, lang), phones.normalize_phones(target, lang)
    return Levenshtein.distance(hyp, ref), len(ref)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class Utterance:
    __slots__ = ("utt", "speaker", "text", "audio", "words", "target", "seconds")

    def __init__(self, row, vocab):
        self.utt, self.speaker, self.text = row["utt"], row["speaker"], row["text"]
        self.audio = row["audio"]["bytes"]
        self.words = row["words"]
        self.target = target_ids(row["words"], vocab)
        self.seconds = None

    def waveform(self):
        from phonemes import audio

        sound = audio.load(io.BytesIO(self.audio))
        self.seconds = len(sound) / 16000
        return sound


def load_split(split, vocab, limit=None, seed=0):
    rows = sorted(load_rows(split), key=lambda r: r["utt"])
    if limit:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return [Utterance(r, vocab) for r in rows]


def parquet_files(paths):
    """The parquet files named by ``paths``: files as given, directories searched for ``*.parquet``."""
    files = []
    for path in map(Path, paths):
        found = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
        if not found or not all(f.is_file() for f in found):
            raise SystemExit(f"--extra-data: no parquet file at {path}")
        files.extend(found)
    return files


def load_extra(paths, vocab, limit=None, seed=0):
    """Utterances of extra parquet files in the speechocean762 schema (``utt`` taken from the audio path)."""
    import pyarrow.parquet as pq

    rows = []
    for file in parquet_files(paths):
        for row in pq.read_table(file).to_pylist():
            row["utt"] = os.path.splitext(row["audio"]["path"])[0]
            rows.append(row)
    rows.sort(key=lambda r: r["utt"])
    if limit:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return [Utterance(r, vocab) for r in rows]


def speaker_split(utterances, val_share=0.1, seed=0):
    speakers = sorted({u.speaker for u in utterances})
    random.Random(seed).shuffle(speakers)
    held = set(speakers[:max(1, round(len(speakers) * val_share))])
    return [u for u in utterances if u.speaker not in held], [u for u in utterances if u.speaker in held]


def batches(utterances, batch_size, shuffle, seed):
    """Batches of similar lengths (less padding), in random order when ``shuffle``."""
    order = list(utterances)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    # sort by audio size inside chunks of 50 batches: similar lengths, still shuffled overall
    chunk = batch_size * 50
    out = []
    for i in range(0, len(order), chunk):
        part = sorted(order[i:i + chunk], key=lambda u: len(u.audio))
        out.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
    if shuffle:
        rng.shuffle(out)
    return out


def collate(batch, extractor, device):
    import torch

    waves = [u.waveform() for u in batch]
    inputs = extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
    longest = max(len(u.target) for u in batch)
    labels = torch.full((len(batch), longest), -100, dtype=torch.long)
    for i, u in enumerate(batch):
        labels[i, :len(u.target)] = torch.tensor(u.target)
    return inputs.input_values.to(device), inputs.attention_mask.to(device), labels.to(device)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model(device, train_layers):
    import torch  # noqa: F401
    from phonemes.phones import ORIGINAL_PHONE_MODEL_NAME as PHONE_MODEL_NAME
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(PHONE_MODEL_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(PHONE_MODEL_NAME, ctc_loss_reduction="mean", ctc_zero_infinity=True,
                                           layerdrop=0.0)
    for p in model.parameters():
        p.requires_grad = False
    layers = model.wav2vec2.encoder.layers
    train_layers = max(0, min(train_layers, len(layers)))
    trainable = list(layers[len(layers) - train_layers:]) + [model.lm_head]
    if getattr(model.wav2vec2.encoder, "layer_norm", None) is not None and model.config.do_stable_layer_norm:
        trainable.append(model.wav2vec2.encoder.layer_norm)  # applied after the last layer
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    logger.info("training %d of %d layers: %.0f M of %.0f M parameters", train_layers, len(layers), n_train / 1e6,
                n_all / 1e6)
    return extractor, model.to(device)


def save_checkpoint(model, extractor, path):
    from phonemes.phones import ORIGINAL_PHONE_MODEL_NAME as PHONE_MODEL_NAME
    from transformers.utils import cached_file

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    extractor.save_pretrained(tmp)
    # the library reads the vocabulary file directly (it never loads the tokenizer, which needs phonemizer)
    shutil.copy(cached_file(PHONE_MODEL_NAME, "vocab.json"), tmp / "vocab.json")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def mdd_scores(log_posteriors, utt, vocab, lang="en"):
    """``(scores, wrong)`` for the expected phones of ``utt`` that have a human score.

    The score is the negated GOP margin of the phone on the force-aligned posteriors (higher:
    more likely mispronounced), the label is human phone accuracy < :data:`HUMAN_BAD_PHONE`.
    Same matching rules as ``train_word_model.features``.
    """
    from phonemes import gop, phones

    if any(w.get("phones-accuracy") is None for w in utt.words):
        return [], []  # no human phone scores (machine-labelled extra data)
    words, groups = phones.get_expected_phones(utt.text, lang, normalize=False)
    if words != [w["text"].lower() for w in utt.words]:
        return [], []
    analysis = gop.analyze(log_posteriors, vocab, groups, words, lang)
    if analysis is None:
        return [], []
    scores, wrong = [], []
    for p in analysis["phones"]:
        word = utt.words[p["word_index"]]
        if len(word["phones"]) != len(groups[p["word_index"]]):
            continue
        scores.append(-p["gop_margin"])
        wrong.append(word["phones-accuracy"][p["position"]] < HUMAN_BAD_PHONE)
    return scores, wrong


def evaluate(model, extractor, utterances, vocab, device, batch_size, amp_dtype, mdd=True):
    """CTC loss, phone error rate (utterances with a target) and per-phone MDD scores of ``utterances``."""
    import torch

    from phonemes.phones import decode_ctc

    model.eval()
    loss_sum, loss_n, edits, ref_len = 0.0, 0, 0, 0
    scores, wrong = [], []
    with torch.no_grad():
        for batch in batches(utterances, batch_size, shuffle=False, seed=0):
            waves = [u.waveform() for u in batch]
            inputs = extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True,
                               return_attention_mask=True)
            values, mask = inputs.input_values.to(device), inputs.attention_mask.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(values, attention_mask=mask).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            frames = model._get_feat_extract_output_lengths(mask.sum(-1)).cpu().tolist()
            for i, u in enumerate(batch):
                lp = log_probs[i, :frames[i]].cpu().numpy()
                if u.target is not None:
                    target = torch.tensor(u.target)
                    loss = torch.nn.functional.ctc_loss(
                        log_probs[i, :frames[i]].unsqueeze(1).cpu(), target.unsqueeze(0), [frames[i]], [len(target)],
                        blank=model.config.pad_token_id, reduction="mean", zero_infinity=True)
                    # "mean" divides by the target length, like the model's own loss
                    loss_sum += float(loss)
                    loss_n += 1
                    heard = decode_ctc(lp, vocab, model.config.pad_token_id, normalize=False).phones
                    e, n = phone_error_rate(heard, [vocab[t] for t in u.target])
                    edits += e
                    ref_len += n
                if mdd:
                    s, w = mdd_scores(lp, u, vocab)
                    scores.extend(s)
                    wrong.extend(w)
    return {
        "loss": loss_sum / max(1, loss_n),
        "per": edits / max(1, ref_len),
        "scores": np.array(scores, dtype=np.float32),
        "wrong": np.array(wrong, dtype=bool),
    }


def best_f1_threshold(wrong, scores):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(wrong, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[best]) if len(thresholds) else 0.0, float(f1[best])


def f1_at(wrong, scores, threshold):
    flagged = scores >= threshold
    tp = int((flagged & wrong).sum())
    precision, recall = tp / max(1, flagged.sum()), tp / max(1, wrong.sum())
    return 2 * precision * recall / max(precision + recall, 1e-12)


def epoch_metrics(model, extractor, train_eval, val, vocab, device, args, amp_dtype, extra_val=()):
    """Train (fixed subset) and validation metrics, with F1 at the threshold of best F1 on train.

    ``extra_val`` (held-out extra-data speakers) adds ``val_extra_loss`` and ``val_extra_per``.
    """
    tr = evaluate(model, extractor, train_eval, vocab, device, args.eval_batch_size, amp_dtype)
    va = evaluate(model, extractor, val, vocab, device, args.eval_batch_size, amp_dtype)
    threshold, train_f1 = best_f1_threshold(tr["wrong"], tr["scores"])
    metrics = {
        "train_loss": tr["loss"], "val_loss": va["loss"], "train_per": tr["per"], "val_per": va["per"],
        "train_f1": train_f1, "val_f1": f1_at(va["wrong"], va["scores"], threshold), "threshold": threshold,
    }
    if extra_val:
        ex = evaluate(model, extractor, extra_val, vocab, device, args.eval_batch_size, amp_dtype, mdd=False)
        metrics.update({"val_extra_loss": ex["loss"], "val_extra_per": ex["per"]})
    return metrics


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def fit(args):
    import torch
    from transformers import get_linear_schedule_with_warmup

    from phonemes import phones
    from phonemes.device import get_device

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = phones.phone_vocab()

    train_all = load_split("train", vocab, args.limit, args.seed)
    train, val = speaker_split(train_all, seed=args.seed)
    train_fit = [u for u in train if u.target is not None]
    train_eval = random.Random(args.seed).sample(train, min(args.train_eval_size, len(train)))
    logger.info("train %d utterances (%d with a target), val %d (%d speakers), train subset for curves %d",
                len(train), len(train_fit), len(val), len({u.speaker for u in val}), len(train_eval))
    extra_val = []
    if args.extra_data:
        extra = load_extra(args.extra_data, vocab, args.extra_limit, args.seed)
        extra_train, extra_val = speaker_split(extra, seed=args.seed)
        extra_val = [u for u in extra_val if u.target is not None]
        extra_fit = [u for u in extra_train if u.target is not None]
        train_fit = train_fit + extra_fit
        logger.info("extra data: %d utterances, train %d (%d speakers), held out %d (%d speakers)", len(extra),
                    len(extra_fit), len({u.speaker for u in extra_fit}), len(extra_val),
                    len({u.speaker for u in extra_val}))

    extractor, model = load_model(device, args.train_layers)
    if args.gradient_checkpointing:
        # non-reentrant: the frozen layers below give inputs without grad, which reentrant checkpointing would cut off
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(math.ceil(len(train_fit) / args.batch_size) / args.accumulate)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    history = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "epochs": [], "steps": []}

    def log_epoch(epoch, running_loss, seconds):
        m = epoch_metrics(model, extractor, train_eval, val, vocab, device, args, amp_dtype, extra_val)
        m.update({"epoch": epoch, "running_train_loss": running_loss, "seconds": seconds})
        history["epochs"].append(m)
        logger.info("epoch %d: loss train %.3f val %.3f | PER train %.3f val %.3f | F1 train %.3f val %.3f (%.0fs)",
                    epoch, m["train_loss"], m["val_loss"], m["train_per"], m["val_per"], m["train_f1"], m["val_f1"],
                    seconds)
        if "val_extra_per" in m:
            logger.info("epoch %d: extra data held out: loss %.3f PER %.3f (machine labels: not used to pick the "
                        "checkpoint)", epoch, m["val_extra_loss"], m["val_extra_per"])
        with open(out / "history.json", "w") as f:
            json.dump(history, f, indent=1)
        return m

    best = log_epoch(0, None, 0.0)  # the original recognizer, before any update
    best_per = best["val_per"]
    history["best_epoch"] = 0
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.wav2vec2.feature_extractor._freeze_parameters()
        t0, losses = time.time(), []
        optimizer.zero_grad(set_to_none=True)
        epoch_batches = batches(train_fit, args.batch_size, shuffle=True, seed=args.seed + epoch)
        for k, batch in enumerate(epoch_batches, 1):
            values, mask, labels = collate(batch, extractor, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(values, attention_mask=mask, labels=labels).loss
            losses.append(float(loss))
            scaler.scale(loss / args.accumulate).backward()
            if k % args.accumulate and k != len(epoch_batches):
                continue
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
            lr = scheduler.get_last_lr()[0]
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            history["steps"].append({"step": step, "epoch": epoch, "lr": lr, "grad_norm": grad_norm,
                                     "loss": float(np.mean(losses[-args.accumulate:]))})
            if step % 20 == 0:
                logger.info("step %d/%d loss %.3f grad norm %.2f lr %.2e", step, total_steps,
                            history["steps"][-1]["loss"], grad_norm, lr)
        m = log_epoch(epoch, float(np.mean(losses)) if losses else None, time.time() - t0)
        if m["val_per"] < best_per:
            best_per = m["val_per"]
            history["best_epoch"] = epoch
            save_checkpoint(model, extractor, out / "checkpoint")
            logger.info("best so far: checkpoint written to %s", out / "checkpoint")
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=1)

    test_report(args, vocab, device, amp_dtype, history)
    plot(out)


def test_report(args, vocab, device, amp_dtype, history):
    """Score the test split with the original recognizer and the best checkpoint; keep the per-phone scores."""
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import Wav2Vec2ForCTC

    out = Path(args.out)
    test = load_split("test", vocab, args.test_limit, args.seed)
    extractor, original = load_model(device, 0)
    results = {"original": evaluate(original, extractor, test, vocab, device, args.eval_batch_size, amp_dtype)}
    del original
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if (out / "checkpoint").exists():
        tuned = Wav2Vec2ForCTC.from_pretrained(out / "checkpoint").to(device)
        results["fine_tuned"] = evaluate(tuned, extractor, test, vocab, device, args.eval_batch_size, amp_dtype)
    else:
        logger.info("no epoch beat the original recognizer on validation PER: no checkpoint to test")
    threshold = history["epochs"][history["best_epoch"]]["threshold"]
    summary, arrays = {}, {}
    for name, r in results.items():
        summary[name] = {"loss": r["loss"], "per": r["per"], "auc": float(roc_auc_score(r["wrong"], r["scores"])),
                         "ap": float(average_precision_score(r["wrong"], r["scores"])),
                         "f1_at_train_threshold": f1_at(r["wrong"], r["scores"], threshold)}
        arrays[f"{name}_scores"], arrays[f"{name}_wrong"] = r["scores"], r["wrong"]
        logger.info("test %-10s loss %.3f PER %.3f AUC %.3f AP %.3f", name, r["loss"], r["per"],
                    summary[name]["auc"], summary[name]["ap"])
    arrays["threshold"] = np.array(threshold)
    np.savez(out / "test_scores.npz", **arrays)
    history["test"] = {"utterances": len(test), **summary}
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=1)


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

# Categorical slots 1-2 of the reference palette (light mode), text and grid inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _axes(title, xlabel, ylabel, size=(7.2, 4.4)):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=size, dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    return fig, ax


def _line(ax, x, y, color, label, markers=True):
    ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=label,
            marker="o" if markers else None, markersize=6, markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=3)


def _end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", color=TEXT, fontsize=8, va="center")


def _reference(ax, value, text, vertical=True):
    style = dict(color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    if vertical:
        ax.axvline(value, **style)
        ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                    textcoords="offset points", color=TEXT_2, fontsize=8)
    else:
        ax.axhline(value, **style)
        ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", color=TEXT_2, fontsize=8, ha="right")


def _legend(ax, loc="best"):
    legend = ax.legend(loc=loc, frameon=False, fontsize=8, labelcolor=TEXT)
    return legend


def _save(fig, path):
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", path)


def _pair(path, epochs, key, title, ylabel, best_epoch, scale=1.0, fmt="{:.3f}", note=""):
    x = [e["epoch"] for e in epochs]
    train = [e[f"train_{key}"] * scale for e in epochs]
    val = [e[f"val_{key}"] * scale for e in epochs]
    fig, ax = _axes(title, "Epoch (0 = original recognizer, before fine-tuning)" + note, ylabel)
    _line(ax, x, train, BLUE, "Train")
    _line(ax, x, val, ORANGE, "Validation")
    up = (train[-1] >= val[-1])
    _end_label(ax, x[-1], train[-1], "Train " + fmt.format(train[-1]), 7 if up else -7)
    _end_label(ax, x[-1], val[-1], "Val " + fmt.format(val[-1]), -7 if up else 7)
    if len(x) > 1:
        _reference(ax, best_epoch, f"best epoch ({best_epoch})")
    ax.set_xticks(x if len(x) <= 20 else x[::max(1, len(x) // 10)])
    ax.set_xlim(min(x) - 0.3, max(x) + max(1.2, 0.18 * (max(x) - min(x))))
    _legend(ax)
    _save(fig, path)


def plot(out):
    """Draw the seven curves into ``out/curves`` from ``history.json`` and ``test_scores.npz``."""
    import matplotlib

    matplotlib.use("Agg")
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

    out = Path(out)
    with open(out / "history.json") as f:
        history = json.load(f)
    curves = out / "curves"
    curves.mkdir(exist_ok=True)
    epochs, steps, best = history["epochs"], history["steps"], history.get("best_epoch", 0)

    # 1-3: per-epoch pairs
    _pair(curves / "1_loss.png", epochs, "loss", "Training vs validation loss", "CTC loss (per target phone)", best,
          note="\nTrain: fixed subset of the train split, scored like validation (no dropout or masking)")
    _pair(curves / "2_per.png", epochs, "per", "Phone error rate", "PER (%)", best, scale=100, fmt="{:.1f} %")
    _pair(curves / "3_f1.png", epochs, "f1", "Training vs validation F1 (mispronounced phones)", "F1", best,
          note="\nValidation F1 at the threshold of best F1 on train")

    # 5-6: per-step
    if steps:
        x = [s["step"] for s in steps]
        fig, ax = _axes("Learning rate", "Optimizer step", "Learning rate")
        _line(ax, x, [s["lr"] for s in steps], BLUE, "Learning rate", markers=False)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_color(TEXT_2)
        _save(fig, curves / "5_learning_rate.png")

        norms = np.array([s["grad_norm"] for s in steps])
        window = max(1, min(25, len(norms) // 10))
        smooth = np.convolve(norms, np.ones(window) / window, mode="valid")
        fig, ax = _axes("Gradient norm", "Optimizer step", "Gradient norm (before clipping)")
        ax.plot(x, norms, color=BLUE, linewidth=1, alpha=0.35, label="Per step", zorder=2)
        if window > 1:
            _line(ax, x[window - 1:], smooth, BLUE, f"Mean of {window} steps", markers=False)
        clip = float(history["config"].get("max_grad_norm", 1.0))
        _reference(ax, clip, f"clipped at {clip:g}", vertical=False)
        _legend(ax, "upper right")
        _save(fig, curves / "6_gradient_norm.png")

    # 4, 7: test-split curves, original vs fine-tuned
    if (out / "test_scores.npz").exists():
        data = np.load(out / "test_scores.npz")
        threshold = float(data["threshold"])
        models = [(name, color, label) for name, color, label in
                  (("fine_tuned", BLUE, "Fine-tuned"), ("original", ORANGE, "Original"))
                  if f"{name}_scores" in data]
        n_test = history.get("test", {}).get("utterances", "?")
        fig, ax = _axes("Precision vs recall (mispronounced phones, test split)",
                        f"Recall ({n_test} test utterances)", "Precision")
        for name, color, label in models:
            wrong, scores = data[f"{name}_wrong"], data[f"{name}_scores"]
            precision, recall, thresholds = precision_recall_curve(wrong, scores)
            ap = average_precision_score(wrong, scores)
            _line(ax, recall, precision, color, f"{label} (AP {ap:.3f})", markers=False)
            if name == "fine_tuned" or len(models) == 1:
                i = min(int(np.searchsorted(thresholds, threshold)), len(thresholds) - 1)
                ax.plot(recall[i], precision[i], "o", markersize=8, color=color, markeredgecolor=SURFACE,
                        markeredgewidth=2, zorder=4)
                _end_label(ax, recall[i], precision[i], f"threshold from train (P {precision[i]:.2f}, R {recall[i]:.2f})", 9)
        _reference(ax, float(data[f"{models[0][0]}_wrong"].mean()), "chance (share of wrong phones)", vertical=False)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        _legend(ax, "upper right")
        _save(fig, curves / "4_precision_recall.png")

        fig, ax = _axes("ROC curve (mispronounced phones, test split)", "False positive rate", "True positive rate",
                        size=(5.6, 5.6))
        for name, color, label in models:
            fpr, tpr, _ = roc_curve(data[f"{name}_wrong"], data[f"{name}_scores"])
            _line(ax, fpr, tpr, color, f"{label} (AUC {auc(fpr, tpr):.3f})", markers=False)
        ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        ax.annotate("chance", (0.62, 0.58), color=TEXT_2, fontsize=8, rotation=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        _legend(ax, "lower right")
        _save(fig, curves / "7_roc.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", action="store_true", help="fine-tune, evaluate on test, plot the curves")
    mode.add_argument("--plots", action="store_true", help="redraw the curves from history.json and test_scores.npz")
    parser.add_argument("--out", help=f"output directory (default: {DEFAULT_OUT}, or {DEFAULT_EXTRA_OUT} with "
                                      "--extra-data)")
    parser.add_argument("--extra-data", nargs="+", metavar="PATH",
                        help="parquet files or directories of extra training rows in the speechocean762 schema "
                             "(e.g. the output of nepali_labels.py)")
    parser.add_argument("--extra-limit", type=int, help="use only this many extra rows (smoke test)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=float, default=0.1, help="share of the steps with a rising learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=4, help="batches per optimizer step")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--train-layers", type=int, default=8, help="top transformer layers trained (of 24)")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="less GPU memory, slower")
    parser.add_argument("--train-eval-size", type=int, default=300, help="train utterances scored for the curves")
    parser.add_argument("--limit", type=int, help="use only this many train utterances (smoke test)")
    parser.add_argument("--test-limit", type=int, help="use only this many test utterances")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = str(DEFAULT_EXTRA_OUT if args.extra_data else DEFAULT_OUT)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    logger.setLevel(logging.INFO)
    for noisy in ("kernels", "matplotlib", "huggingface_hub", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    if args.fit:
        fit(args)
    else:
        plot(args.out)


if __name__ == "__main__":
    main()
