# Server image: FastAPI + every ML module, CPU only.
# Build context is the repository root (see docker-compose.yml):
#   docker build -f server/Dockerfile -t ielts-server .
# The Wav2Vec2 phone recognizer (about 1.2 GB) and Parakeet (about 2.5 GB) are downloaded on first start into $HF_HOME:
# mount a volume there so it happens once.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/models \
    DEVICE=cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, from server/uv.lock (torch comes from the CPU wheel index on Linux),
# so that a code change does not reinstall them. The ML modules are path dependencies (../ml/*).
COPY ml/phonemes/pyproject.toml ml/phonemes/README.md /app/ml/phonemes/
COPY ml/parakeet/pyproject.toml ml/parakeet/README.md /app/ml/parakeet/
COPY ml/language/pyproject.toml ml/language/README.md /app/ml/language/
COPY ml/fluency/pyproject.toml ml/fluency/README.md /app/ml/fluency/
COPY ml/band/pyproject.toml ml/band/README.md /app/ml/band/
COPY server/pyproject.toml server/uv.lock server/.python-version /app/server/
WORKDIR /app/server
RUN uv sync --frozen --no-dev --no-install-project --no-install-local

COPY ml/phonemes/src /app/ml/phonemes/src
COPY ml/parakeet/src /app/ml/parakeet/src
COPY ml/language/src /app/ml/language/src
COPY ml/fluency/src /app/ml/fluency/src
COPY ml/band/src /app/ml/band/src
COPY server/app /app/server/app
COPY server/server.py /app/server/
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && mkdir -p /models && chown app /models
USER app

ENV HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000
# Healthy once the models are loaded (the first start downloads them: allow time).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20m --retries=3 \
    CMD ["/app/server/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"]
CMD ["/app/server/.venv/bin/python", "server.py"]
