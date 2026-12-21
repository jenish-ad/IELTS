# ielts-phonemes

Pronunciation assessment at the level of individual sounds (AGPL-3.0-or-later). English only.

```python
import phonemes
from phonemes.audio import load

phonemes.load_models(device="cpu")                      # once; "auto" picks CUDA when available
waveform = load("answer.webm")                          # 16 kHz mono float32 (needs ffmpeg for webm/m4a)
result = phonemes.analyze(waveform, "The city where I grew up has changed a lot.")  # read sentence
result = phonemes.analyze(waveform)                     # free speech: no expected text
```

## What it measures

- **Four scores, 0 to 100:** `total`, `accuracy` (how close each sound is), `fluency` (rate, pauses,
  hesitations) and `prosodic` (rhythm, stress, intonation). They are learned from the ratings of five experts
  on [speechocean762](https://github.com/jimbozhang/speechocean762), multiplied by ten: a good learner reading
  sits around 80.
- **Every word**, with its timing, the expected and heard sounds (IPA) and the probability that an expert would
  reject it. Each sound also gets its own probability.
  - With the sentence, words are `mispronounced` or `missing`, and speech that is not in the sentence is
    reported in `extra`.
  - Without it, words are `unclear`.
- **Reliability:** `audio_quality` (level, clipping, noise, duration), plus `reliable` and `reasons`. When
  `reliable` is false (the recording does not match the sentence, words were not said, too little speech, a
  poor recording), the scores are still returned but should not be shown as they are.

`phonemes.analyze()` documents every field of the result.

## How it works

1. `facebook/wav2vec2-lv-60-espeak-cv-ft` recognizes the sounds actually said, straight from the audio.
2. The expected sounds come from CMUdict. They are force-aligned on the recognizer's frame posteriors
   (CTC Viterbi, in numpy, `alignment.py`). Every expected sound gets a time span and goodness-of-pronunciation
   features (`gop.py`).
3. A small network and gradient-boosted trees (`weights/word_mdd_en.json`) turn these features, together with
   the recognizer's hidden states, into the probability that each sound, then each word, is wrong. A word is
   flagged above 0.35, the point of best F1 against the raters. A logistic model
   (`weights/word_missing_generic.json`) finds words that were not said.
4. Gradient-boosted trees (`weights/scorer_en.json`) map 53 utterance features to the four scores: aggregated
   GOP, speech rate, pauses, rhythm, pitch and energy.
5. `facebook/wav2vec2-large-960h` transcribes the audio. Without a sentence, the recording is cut at its pauses,
   each part is transcribed, and the transcript stands in for the sentence. A scorer trained for that case
   (`weights/free_scorer_en.json`) also reads the recognizer's pooled hidden states.

   A transcript made elsewhere can replace this step: `analyze(waveform, text, transcript={"text": ...,
   "words": [{"word", "start", "end"}, ...]})`. Free speech then gets, in each part, the words whose middle falls
   in it, and a read sentence's `transcribe` and `word_error_rate` come from `text`. The server passes Parakeet's
   transcript (`ml/parakeet`) and calls `load_models(transcription=False)`, so `wav2vec2-large-960h` is never
   loaded there. The free scorer was trained on `wav2vec2-large-960h` transcripts; on the recordings tried, its
   scores moved by under a point with Parakeet's.

The two Wav2Vec2 checkpoints (about 2.4 GB) are downloaded from the Hugging Face Hub on first use. The models in
`weights/` are plain JSON: scikit-learn trees and networks exported to JSON, read in numpy.

### What was left out

Languages other than English and their models, espeak, TTS, the acoustic DTW distance and phoneme traces,
visemes, the CLI, the browser/JS port, the distilled student models, and the WavLM, ZIPA, telephone and group
experiments.

## Accuracy

On the speechocean762 test split (2,500 utterances, speakers not seen in training), figures from the `metrics`
key of each model file:

| | total | accuracy | fluency | prosodic |
|---|---|---|---|---|
| Read sentence, Pearson with the experts | 0.79 | 0.74 | 0.82 | 0.81 |
| Free speech (prompt hidden), Pearson | 0.71 | 0.68 | 0.79 | 0.78 |

- **Words** (expert accuracy below 5 of 10 counts as wrong): AUC 0.92. At the shipped threshold, 53 % of the
  flagged words are wrong for the experts, and half of the wrong words get flagged.
- **Sentence match:** AUC 0.996 for telling a reading of the sentence from another sentence or a half-read one.
- **Missing words:** 83 % found, with 0.7 % false alarms.

speechocean762 is short read sentences by Mandarin speakers. Long spontaneous IELTS answers and other first
languages have not been measured. `training/evaluate.py` checks the scores against your own ratings.

It gives the same scores as the reference implementation on `tests/assets/developer1.flac`
(`PHONEMES_MODEL_TESTS=1 uv run pytest tests/test_parity.py`).

## Tests

```bash
uv run pytest                                          # from ml/phonemes, no model download
PHONEMES_MODEL_TESTS=1 uv run pytest tests/test_parity.py   # with the real models
```

## Retraining

Run from `ml/phonemes` with the training extra: `uv run --extra training python training/<script>.py`.
The data and caches go to `data/phonemes/` at the repository root: `raw/` holds the parquet, `processed/` the
posteriors, hidden states and feature tables. `$PHONEMES_DATA_DIR` moves them. `--fit` writes to
`src/phonemes/weights/`; `--no-write` only reports, and `--out` writes elsewhere.

```bash
python training/dataset.py --split all                 # download speechocean762 (both splits)

# 1. word model: cache posteriors + hidden states (about 30 min and 1.4 GB per split on CPU), GOP features, fit
python training/train_word_model.py --extract train
python training/train_word_model.py --extract test
python training/train_word_model.py --features train
python training/train_word_model.py --features test
python training/train_word_model.py --fit              # -> weights/word_mdd_en.json

# 2. read-sentence scorer (reads the word model: train it first)
python training/train_scorer.py --features train
python training/train_scorer.py --features test
python training/train_scorer.py --fit                  # -> weights/scorer_en.json

# 3. free-speech scorer
python training/train_free_scorer.py --transcribe train
python training/train_free_scorer.py --transcribe test
python training/train_free_scorer.py --features train
python training/train_free_scorer.py --features test
python training/train_free_scorer.py --fit             # -> weights/free_scorer_en.json

# 4. check the shipped models against human ratings (Pearson, 95 % interval)
python training/evaluate.py --speechocean test --sample 500
python training/evaluate.py my_manifest.csv --group-by first_language
```

### Fine-tuning the phone recognizer (optional)

`training/train_recognizer.py` fine-tunes `facebook/wav2vec2-lv-60-espeak-cv-ft` on speechocean762 with CTC. The
target is what the speaker actually said: the canonical phones with the annotated mispronunciations applied.
The 8% of utterances with an unidentified sound (`<unk>`) have no target and are skipped. Only the top
`--train-layers` transformer layers (default 8 of 24) are trained, so it fits a 6 GB GPU. Validation uses
10% of the train speakers; the test split is read only at the end.

```bash
python training/train_recognizer.py --fit              # about 3 h on a 6 GB laptop GPU (RTX 4050)
python training/train_recognizer.py --fit --limit 60 --epochs 2 --test-limit 30 --train-layers 2 --batch-size 2  # smoke test
python training/train_recognizer.py --plots            # redraw the curves from the saved logs
```

It writes to `data/phonemes/recognizer/`:

- `checkpoint/`: the epoch with the lowest validation PER
- `history.json`: every logged value
- `test_scores.npz`: per-phone error scores on the test split, original and fine-tuned
- `curves/`: seven PNG charts

| Curve | X | Y |
|---|---|---|
| `1_loss` | epoch | CTC loss, train vs validation |
| `2_per` | epoch | phone error rate, train vs validation |
| `3_f1` | epoch | F1 for mispronounced phones (human phone score < 2, GOP margin as the score), train vs validation |
| `4_precision_recall` | recall | precision on test, original vs fine-tuned |
| `5_learning_rate` | step | learning rate (linear warmup, then linear decay) |
| `6_gradient_norm` | step | gradient norm before clipping |
| `7_roc` | false positive rate | true positive rate on test, original vs fine-tuned |

Epoch 0 is the original recognizer, before any update. "Train" in the per-epoch curves is a fixed subset of 300
train utterances, scored the same way as validation (no dropout or masking).

The PR and ROC curves end in a straight segment. About two thirds of the phones have a GOP margin of exactly 0,
because the expected phone wins on every frame, and no threshold can split that tie.

To use the checkpoint, set `PHONEMES_PHONE_MODEL=data/phonemes/recognizer/checkpoint`. The word model and both
scorers were trained on the original recognizer's posteriors, so rerun steps 1-3 with that variable set before
trusting the scores. Give that recognizer its own folders, so that its caches and weights never mix with the
shipped ones:

```bash
export PHONEMES_PHONE_MODEL=data/phonemes/recognizer/checkpoint
export PHONEMES_WEIGHTS_DIR=data/phonemes/recognizer/weights      # where --fit writes, and where the library looks first
export PHONEMES_PROCESSED_DIR=data/phonemes/recognizer/processed  # posterior and feature caches
```

The library reads a model from `$PHONEMES_WEIGHTS_DIR` when it is there, else from the shipped `weights/` (the
missing-word model is never retrained). The server takes both variables from the root `.env`.

#### Nepali answer clips as extra training data

`training/nepali_labels.py` turns the answer clips of `datasets/speaking/` into rows in the speechocean762
schema: dictionary phones, plus the Nepali-typical sound changes (v/w/b, z→s, th→t, sh/s, final t/d dropped,
tense/lax vowels) that the recognizer hears clearly, written as `mispronunciations`. They are machine labels:
the human score fields stay null and the rows are left out of the F1/AUC/AP metrics.

```bash
python training/nepali_labels.py                    # ~25 min: data/phonemes/raw/nepali/{nepali.parquet,report.json}
python training/train_recognizer.py --fit --gradient-checkpointing --extra-data ../../data/phonemes/raw/nepali
```

With `--extra-data` the recognizer goes to `data/phonemes/recognizer_extra/`; the checkpoint is still picked on
the speechocean762 validation PER (human labels).

Each script also has `--report`, which scores the shipped model on the test split. The missing-word model
(`weights/word_missing_generic.json`) is used as it is: it has no training script here.

## Licence

AGPL-3.0-or-later. CMUdict is under its
own BSD-style licence (`src/phonemes/data/cmudict.LICENSE`).
