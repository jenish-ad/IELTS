# IELTS Speaking Assessment

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Node.js and npm](https://nodejs.org/)
- [FFmpeg](https://ffmpeg.org/download.html) available on your PATH
- Optional: NVIDIA GPU with a compatible CUDA setup

## Install

Open a terminal in the project root.

```text
backend/    FastAPI platform API: auth, submissions, quotas, MongoDB
ml/         Scoring service: transcription, fluency, scoring (speaking first)
web/        Next.js app
datasets/   Evaluation and calibration recordings (not tracked)
```

### Python (backend and ml)

`backend/` and `ml/` are separate uv projects, each with its own `uv.lock` and `.venv`. See [backend/README.md](backend/README.md) and [ml/README.md](ml/README.md).

```powershell
cd backend; uv sync; uv run uvicorn app.main:app
cd ..\ml; uv sync; uv run python -m ml.pipeline.runner path\to\answer.mp3
```

### Frontend

```powershell
cd web
npm run dev
cd ..
```

### Git hooks

From the project root:

```powershell
uvx pre-commit install
uvx pre-commit run --all-files
```

`uvx` runs pre-commit as a tool; it does not install it into the workspace.

### Verify FFmpeg

```powershell
ffmpeg -version
```
