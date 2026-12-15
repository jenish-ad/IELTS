# IELTS speaking assessment backend

The FastAPI service. Speech analysis lives in the `ielts-ml` package in [`../ml`](../ml/README.md), which the backend depends on through the uv workspace.

Use Python 3.10, uv, and FFmpeg on PATH. Install from the repository root, then start the API from `backend/`:

```powershell
uv sync --all-packages --python 3.10
cd backend
uv run uvicorn app.main:app
```

The API exposes `GET /` as a health check. HTTP audio upload is pending.

## Structure

```text
backend/
├── app/
│   └── main.py                      # FastAPI app and health route
├── pyproject.toml                   # API dependencies and FastAPI entry point
└── README.md
```
