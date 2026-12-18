# ielts-speaking

An IELTS Speaking assessment platform. The first module scores **pronunciation**: record or upload a clip, give
the sentence you read (or nothing, for free speech), and get an overall score with accuracy, fluency and prosody,
plus the words and sounds to work on. Vocabulary, grammar and fluency come later as sibling ML modules.

The pronunciation module is a port of [OpenPronounce](https://github.com/OpenPronounce/OpenPronounce).

```
ml/phonemes/   ielts-phonemes   pronunciation analysis (Wav2Vec2, forced alignment, models trained on speechocean762)
server/        ielts-server     FastAPI: POST /api/phonemes/analyze, GET /api/health
web-client/    Next.js 15       home page and /pronunciation
data/          local datasets and caches, gitignored (only READMEs tracked)
```

No database, no accounts, no background jobs. The ML models load once, when the server starts.

## Run with Docker

```bash
docker compose up --build
```

Open http://localhost:3000. The first start downloads the two Wav2Vec2 models (about 2.4 GB) into the `hf-cache`
volume, so the server takes a few minutes before it answers. `docker compose ps` shows it `healthy` once the
models are loaded. The image runs on CPU.

## Run locally

Requirements: [uv](https://docs.astral.sh/uv/), Node.js 20+ with npm, and ffmpeg on the `PATH` (it decodes the
browser recordings).

```bash
# Server on http://localhost:8000 (the first start downloads the models).
# server/ has its own uv.lock and .venv: uv creates the environment (Python 3.11) on the first run.
cd server
cp .env.example .env          # optional: HOST, PORT, DEVICE=cpu|cuda, CORS_ORIGINS, MAX_UPLOAD_MB...
uv run server.py --reload     # flags: --host, --port, --reload

# Web client on http://localhost:3000, in another terminal
cd web-client
cp .env.example .env.local    # optional: NEXT_PUBLIC_API_URL
npm install
npm run dev
```

On Windows, uv installs the CUDA 12.8 build of torch, so `DEVICE=auto` uses an NVIDIA GPU when there is one. On
Linux (and in Docker) it installs the CPU build. On macOS it uses PyPI's build.

The API is documented at http://localhost:8000/docs.

## Tests and checks

```bash
cd ml/phonemes && uv run pytest     # library, no model download (own .venv)
cd server && uv run pytest          # API, with the ML module mocked
cd web-client && npm run lint && npm run build
```

`PHONEMES_MODEL_TESTS=1 uv run pytest tests/test_parity.py` (in `ml/phonemes`) checks that the scores match
OpenPronounce with the real models.

## Adding an ML module

Each assessment is a package under `ml/<name>/` that exposes `load_models()` and `analyze()`, keeps its weights,
training scripts and tests to itself, and never imports another module. The server adds a route, a service and
a schema for it, and the web client adds a page and a components folder. [ml/README.md](ml/README.md) spells out
the contract and the checklist. Adding vocabulary changes nothing in `ml/phonemes/`.

## Licence

[AGPL-3.0-or-later](LICENSE), because the pronunciation module derives from OpenPronounce (AGPL-3.0-or-later,
Copyright (c) 2025-2026 Jean-François Lépine). If you run this as a network service, the AGPL requires you to
offer its source to its users. [NOTICE](NOTICE) lists the third-party components: CMUdict (BSD-style), the
speechocean762-trained models, and the Wav2Vec2 checkpoints downloaded at run time (Apache-2.0).
