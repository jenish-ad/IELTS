# band: overall IELTS Speaking band

Predicts the overall band of a speaking test (e.g. 6.5) from what the other modules measured on its answers:
pronunciation (`phonemes`), fluency (`fluency`), vocabulary and grammar (`language`). The model is XGBoost,
trained on the band-labelled IELTS tests of Nepali candidates in `datasets/speaking/` (the band is in each
folder name).

It never runs another module: the caller passes their results in. The server's `POST /api/band/predict` takes
them as the other endpoints returned them.

## Use

```python
import band

band.load_models()                     # weights/model.json
result = band.analyze([                # one dict per answer of the test
    {"seconds": 41.3, "text": parakeet_result["text"],
     "pronunciation": phonemes_result, "fluency": fluency_result, "language": language_result},
    ...
])
result["band"]        # 6.5
result["criteria"]    # {"fluency": -0.12, "pronunciation": 0.04, "vocabulary": 0.09, "grammar": 0.01}
```

| Field | Meaning |
|---|---|
| `band` | the prediction rounded to the nearest half band, as IELTS reports it; `band_raw` unrounded |
| `baseline` | the training average: the prediction with no information |
| `criteria` | bands each criterion moved the prediction away from `baseline` (SHAP values, summed per criterion); `baseline` + their sum = `band_raw` |
| `features`, `contributions` | every model input (`null` where not assessed) and its SHAP value |
| `reliable`, `warnings` | false under 60 s of speech in the test, or when a criterion was not assessed |

Any of `pronunciation`, `fluency` and `language` may be `None`: XGBoost treats the features as missing and
the band is flagged unreliable.

## Features

One row per test (`features.py`). Per-answer features are averaged over the answers of 8 s or more, weighted
by length; vocabulary measures are taken over all the words of the test. Every feature is a rate, a ratio or a
score, never a count, so a three-answer test in the app and a fourteen-answer recorded test are on one scale.

| Criterion | Features | From |
|---|---|---|
| Fluency | mean length of run, repetitions per 100 words, articulation rate, speech rate, mid-clause pauses per minute, pause ratio, long pauses per minute, fillers per minute | `fluency.analyze()["features"]`: the raw measures, not the 0-1 sub-scores, whose anchors were tuned on these same candidates |
| Pronunciation | total, accuracy, fluency and prosodic scores; share of unclear words | `phonemes.analyze()` (free mode, Parakeet's words) |
| Vocabulary | Gemini's vocabulary score; MTLD (lexical diversity that does not fall with length); mean word length; share of words of 7 letters or more | `language.analyze()`, the transcript |
| Grammar | Gemini's grammar score | `language.analyze()` |

Each feature is held to a direction (`DIRECTION`, XGBoost monotone constraints): more fillers can never raise
the band, a higher pronunciation score can never lower it. With 73 candidates the trees would otherwise
learn noise.

## Accuracy

73 candidates (1,027 answers of 8 s or more), 10 x 5-fold cross-validation by candidate, stratified by band.
*Full* is a candidate's whole recorded test (about 14 answers); *short* is three of their answers (the cue
card and two others), as in the app. MAE is in bands, unrounded; the rest use the prediction rounded to the
half band. From `data/band/report.txt`:

| Model | Test | MAE | Exact | Within 0.5 | Spearman ρ | QWK |
|---|---|---|---|---|---|---|
| Always the average band | | 0.40 | 43% | 84% | – | 0.00 |
| Ridge (linear) | full | 0.33 | 43% | 93% | 0.68 | 0.63 |
| Ridge (linear) | short | 0.36 | 43% | 91% | 0.63 | 0.63 |
| **XGBoost** | full | **0.33** | 42% | **94%** | 0.67 | **0.66** |
| **XGBoost** | short | **0.35** | 42% | **92%** | 0.65 | **0.67** |

Per band (XGBoost, full tests, mean prediction): 5.5 → 6.01 (4 candidates), 6.0 → 6.24 (23), 6.5 → 6.46 (31),
7.0 → 6.72 (7), 7.5 → 7.29 (5), 8.0 → 7.06 (2), 8.5 → 7.78 (1).

Read these with care:

- **The bands are bunched**: 54 of 73 candidates are 6.0 or 6.5, so always answering 6.5 is already within
  half a band 84% of the time. The gain over that, 0.40 → 0.33 bands, is the real measure.
- **The ends are pulled to the middle.** Bands 5.5 and 8.0-8.5 have seven candidates between them; there is
  nothing below 5.5 or above 8.5, and trees cannot predict outside the range they were trained on.
- **XGBoost and ridge are level** on this data (MAE 0.325 against 0.326). XGBoost is shipped for its
  explanations (SHAP per criterion) and missing-value handling; with more candidates the comparison should be
  run again.
- With 73 candidates the MAE has a confidence interval of roughly ±0.06 bands.
- The most important features (mean |SHAP|): Gemini's grammar score, the pronunciation total, MTLD,
  articulation rate, pause ratio and speech rate.

## Train

Each step runs where its module is installed. The server's environment has them all.

```
# 0. Parakeet transcripts and fluency features of every answer clip (see ml/fluency/README.md, "Calibrate")
#    -> data/fluency/transcripts.jsonl, data/fluency/calibration/features.csv
# 1. pronunciation of every answer of 8 s or more (GPU: about 20 min)
cd server
uv run python ../ml/band/training/extract_pronunciation.py      # -> data/band/pronunciation.jsonl
# 2. Gemini vocabulary and grammar of every answer (about 1,000 calls; GEMINI_API_KEY from .env; --rpm 14
#    keeps under the free tier's 15 a minute)
uv run python ../ml/band/training/extract_language.py           # -> data/band/language.jsonl
# 3. join, then train and cross-validate
cd ../ml/band
uv run python training/build_dataset.py                         # -> data/band/answers.jsonl, candidates.csv
uv run --extra training python training/train.py                # -> src/band/weights/, data/band/report.txt
uv run --extra training python training/plot.py                 # -> data/band/charts/*.png
```

Steps 1 and 2 are resumable: run them again after an interruption or a quota error.

## Tests

`uv run pytest`: synthetic features and a tiny model trained in the test, no weights or data needed.
