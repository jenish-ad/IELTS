# backend

The FastAPI platform API. It will own auth, quotas, submissions, MongoDB persistence, and the webhook that receives results from [`../ml`](../ml/README.md). It talks to ml over HTTP only and does not import the `ml` package.

Use Python 3.12 and uv. `backend/` is a standalone uv project with its own `uv.lock` and `.venv`:

```powershell
cd backend
uv sync
uv run uvicorn app.main:app
```

The API exposes `GET /` as a health check.

## Structure

```text
backend/
├── app/
│   └── main.py                      # FastAPI app and health route
├── pyproject.toml                   # API dependencies and FastAPI entry point
└── README.md
```
