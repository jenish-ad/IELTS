# ielts-phonemes

Pronunciation assessment at the level of individual sounds, ported from
[OpenPronounce](https://github.com/OpenPronounce/OpenPronounce) (AGPL-3.0-or-later). English only.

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

`phonemes.analyze()` documents every field of the result. Field names follow OpenPronounce's
`docs/reference.md`.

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

The two Wav2Vec2 checkpoints (about 2.4 GB) are downloaded from the Hugging Face Hub on first use. The models in
`weights/` are plain JSON: scikit-learn trees and networks exported to JSON, read in numpy.

### What was left out of OpenPronounce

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

This port gives the same scores as OpenPronounce on `tests/assets/developer1.flac`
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

Each script also has `--report`, which scores the shipped model on the test split. The missing-word model
(`weights/word_missing_generic.json`) comes from OpenPronounce as it is. Its training script
(`benchmarks/missing_extra.py` there) was not ported.

## Licence

AGPL-3.0-or-later, like OpenPronounce. See `LICENSE` and `NOTICE` at the repository root. CMUdict is under its
own BSD-style licence (`src/phonemes/data/cmudict.LICENSE`).
