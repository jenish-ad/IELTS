# IELTS speaking assessment ML

The `ielts_ml` package transcribes speaking recordings and measures fluency. The backend imports it; you can also run it on its own.

Use Python 3.10, uv, and FFmpeg on PATH. `ml/` and `backend/` share one uv workspace, so install once from the repository root:

```powershell
uv sync --all-packages --python 3.10
```

To assess a recording of one candidate answer, run this from the repository root or from `ml/`:

```powershell
uv run python -m ielts_ml.pipeline.runner path/to/answer.mp3
```

The CLI saves results to `output/<audio-stem>_assessment.json` at the repository root. Pass `--output path/to/result.json` to choose another location. Speech models download on first use. Set `IELTS_MODEL_ARTIFACTS_DIR` to use a cache directory other than `ml/model_artifacts/`.

For a quick transcription-only check, put the temporary recording at `interview.mp3` in the repository root and run the command below. Pass a recording path as an argument to use a different file.

```powershell
uv run python -m ielts_ml.model_loaders.whisperx
```

## Band-score model

`ielts_ml.training` trains `facebook/wav2vec2-base` to estimate a speaking band from audio alone. Each folder in `ml/dataset/` named `band-<whole>-<half>-<id>` is one candidate. Its band is the label for every `clips/*-answer.wav` in it; examiner questions (`*-qa.wav`) and unlabelled folders are skipped. Training converts the clips to 16 kHz mono once and stores them in `ml/model_artifacts/audio_cache/`.

```powershell
# Frozen embeddings + ridge regression: fast; cross-validates every layer and saves the best
uv run python -m ielts_ml.training.baseline

# Fine-tuning: cross-validate by speaker first, then train the final model on everyone
uv run python -m ielts_ml.training.finetune --cv
uv run python -m ielts_ml.training.finetune --full

# Estimate a band from one candidate's answers (a folder, or several files)
uv run python -m ielts_ml.training.predict path/to/answers/ [--model finetuned]
```

Cross-validation splits by speaker, so no candidate's voice appears in both training and validation. It reports speaker-level MAE, the share of rounded bands that are exact or within 0.5, and Pearson r, next to a baseline that always predicts the training mean. A model only helps if it beats that baseline. The prediction for a candidate is the mean over their answers, rounded to the nearest 0.5; a single short answer gives a noisy estimate.

Fine-tuning fits a 6 GB GPU with the defaults: 8-second random crops, batch 8 with 2-step gradient accumulation, bfloat16, gradient checkpointing, and a frozen CNN feature encoder. The sampler weights every speaker equally and boosts rare bands. Models are saved in `ml/model_artifacts/band_scorer/`.

With 73 candidates, most of them band 6.0–6.5, estimates outside that range are pulled toward the middle. Audio mainly reflects fluency and pronunciation, not vocabulary or grammar.

## Structure

```text
ml/
├── src/ielts_ml/
│   ├── config.py                    # Project and model cache paths
│   ├── schemas/
│   │   ├── analysis.py              # Transcription and fluency types
│   │   └── speaking_result.py       # Speaking report type
│   ├── model_loaders/
│   │   └── whisperx.py              # Speech model loading and inference
│   ├── pipeline/
│   │   ├── runner.py                # Assessment workflow and CLI
│   │   └── fluency.py               # Metrics from aligned word timings
│   ├── training/
│   │   ├── data.py                  # Dataset discovery, audio cache, speaker folds, metrics
│   │   ├── baseline.py              # Frozen wav2vec2 embeddings + ridge regression
│   │   ├── finetune.py              # wav2vec2 fine-tuning for band regression
│   │   └── predict.py               # Band estimate for new recordings
│   └── services/
│       ├── audio.py                 # FFmpeg audio conversion
│       └── storage.py               # JSON result output
├── dataset/                         # Training and evaluation recordings (not tracked)
├── model_artifacts/                 # Downloaded model cache (not tracked)
└── pyproject.toml                   # ML dependencies, including CUDA PyTorch
```

## Audio-to-result workflow

1. The CLI accepts a local audio path. FFmpeg converts the recording into a temporary 16 kHz mono WAV.
2. WhisperX transcribes the recording and uses its language-specific alignment model to assign word timings. English uses wav2vec2 by default.
3. The fluency module calculates speech rate, pauses, fillers, and repetitions from usable word timings. If alignment fails or produces no usable timings, the result still includes the transcript and reports fluency as unavailable.
4. The runner assembles `transcription`, `fluency`, and `warnings`, then the storage service writes the JSON file.

BERT and Qwen analysis, an ordered scoring feature vector, and XGBoost band prediction are pending. The current workflow ends with transcription and fluency metrics.
