# ielts-grammar-vocab

Scores a transcript for IELTS Speaking **Grammatical Range and Accuracy** and **Lexical Resource** with
the Gemini API. When a locally trained XGBoost model is installed, it also predicts an overall speaking band
from the phoneme error rate and the two Gemini criterion scores.

The Gemini scores use the IELTS 0–9 band scale; the phoneme error rate is the raw ratio returned by
`phonemes.analyze()` (not a percentage). Gemini only evaluates the supplied transcript, not the audio.

## Assessment

```python
import grammar_vocab

grammar_vocab.load_models()
result = grammar_vocab.analyze(
    "I have lived in this city for five years, and I enjoy its lively culture.",
    pronunciation_error_rate=0.12,
    api_key="...",
)
```

The result contains `grammar_score`, `vocabulary_score`, criterion-specific feedback and improvement lists.
`predicted_band` is a number from 0 to 9 when a trained model and a phoneme error rate are both available;
otherwise it is `None` and `prediction_unavailable_reason` explains why.

Set `GEMINI_API_KEY` in `server/.env`. `GEMINI_MODEL` defaults to `gemini-2.5-flash`. API keys are only used
by the server and are never sent to the browser.

## Training the band predictor

There is no IELTS Speaking dataset with human-rated overall bands in this repository. Do not treat generated
or synthetic labels as model training data. Collect representative answers with an expert-assigned overall
band and the three corresponding features, then prepare a CSV with these exact headers:

```csv
phoneme_error_rate,grammar_score,vocabulary_score,band_score
0.12,6.5,7.0,6.5
```

Run the training script with at least 10 complete, human-labelled rows:

```bash
uv run --extra training python training/train_band_model.py --input path/to/labelled-scores.csv
```

The script holds out 20% of the rows for a basic MAE report, fits an `XGBRegressor` on the remaining data,
then refits on all labelled rows and writes `src/grammar_vocab/weights/overall_band.json`. The held-out metric is only a sanity check; a
credible predictor needs a much larger, representative dataset, speaker-independent evaluation, and ongoing
calibration against expert ratings.

The XGBoost dependency is optional so a deployment without a trained model does not install its large runtime.
After generating the model, install it in the server environment with `uv sync --extra band-prediction`.

## Tests

```bash
uv run pytest
```
