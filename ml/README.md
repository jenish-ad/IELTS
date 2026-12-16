# ml

The IELTS scoring service. It currently transcribes speaking recordings and measures fluency. It will become a FastAPI job API plus an `arq` worker that scores speaking answers. Writing will follow later.

Use Python 3.12, uv, and FFmpeg on PATH. `ml/` is a standalone uv project with its own `uv.lock` and `.venv`:

```powershell
cd ml
uv sync
```

To assess a recording of one candidate answer:

```powershell
uv run python -m ml.pipeline.runner path/to/answer.mp3
```

The CLI saves results to `output/<audio-stem>_assessment.json` at the repository root. Pass `--output path/to/result.json` to choose another location. Speech models download on first use. Set `IELTS_MODEL_ARTIFACTS_DIR` to use a cache directory other than `ml/model_artifacts/`.

For a quick transcription-only check:

```powershell
uv run python -m ml.model_loaders.whisperx path/to/answer.mp3
```

Recordings for evaluation and calibration live outside this service, in [`../datasets/`](../datasets/). They are not tracked by git and not copied into Docker images.

## Structure

```text
ml/
├── src/ml/
│   ├── config.py                    # Project and model cache paths
│   ├── schemas/
│   │   ├── analysis.py              # Transcription and fluency types
│   │   └── speaking_result.py       # Speaking report type
│   ├── model_loaders/
│   │   └── whisperx.py              # Speech model loading and inference
│   ├── pipeline/
│   │   ├── runner.py                # Assessment workflow and CLI
│   │   └── fluency.py               # Metrics from aligned word timings
│   └── services/
│       ├── audio.py                 # FFmpeg audio conversion
│       └── storage.py               # JSON result output
├── model_artifacts/                 # Downloaded model cache (not tracked)
└── pyproject.toml                   # Dependencies, including CUDA PyTorch
```

## Audio-to-result workflow

1. The CLI accepts a local audio path. FFmpeg converts the recording into a temporary 16 kHz mono WAV.
2. WhisperX transcribes the recording and uses its language-specific alignment model to assign word timings. English uses wav2vec2 by default.
3. The fluency module calculates speech rate, pauses, fillers, and repetitions from usable word timings. If alignment fails or produces no usable timings, the result still includes the transcript and reports fluency as unavailable.
4. The runner assembles `transcription`, `fluency`, and `warnings`, then the storage service writes the JSON file.
