# ML modules

Each folder here is one assessment of IELTS Speaking: `phonemes/` (pronunciation) and
`grammar_vocab/` (Gemini grammar/vocabulary scoring and an optional XGBoost band predictor). Modules are
independent: adding one never touches another.

## The module contract

Every module `ml/<name>/`:

1. **Is its own uv project**, named `ielts-<name>`, with its code in `src/<name>/`. The server installs it as an
   editable path dependency; running its tests (`uv run pytest` in `ml/<name>/`) gives it its own `.venv`.
2. **Exposes `load_models()` and `analyze(...) -> dict` from `src/<name>/__init__.py`.**
   - `load_models(device=None)` loads every model once. The server calls it at startup.
   - `analyze(...)` takes the input it needs (a 16 kHz mono float32 waveform, a transcript, or both)
     and returns a JSON-serializable dict. Document its fields in the docstring and in the module README.
   - It may also expose `models_loaded() -> bool`, which the server's `/api/health` reports.
3. **Keeps its files in fixed places:**
   - trained weights in `src/<name>/weights/`, shipped with the package;
   - training and evaluation scripts in `training/`, with argparse CLIs, writing to `src/<name>/weights/`;
   - datasets and caches in `data/<name>/` at the repository root (gitignored, only READMEs tracked).
4. **Has its own `tests/` and `README.md`, and never imports another ML module.** Tests run with
   `uv run pytest` from the module folder without downloading a model. Tests that need real models are
   skipped unless an environment variable turns them on.

## Adding a module (example: vocabulary)

```
ml/vocabulary/
├── pyproject.toml           # name = "ielts-<name>", its own dependencies, dev group with pytest
├── README.md                # what it measures, accuracy, how to retrain
├── src/<name>/
│   ├── __init__.py          # from .api import analyze, load_models, models_loaded
│   ├── api.py
│   └── weights/
├── training/
└── tests/
data/vocabulary/             # raw/ and processed/, gitignored
```

Then wire it in:

| Where | What |
|---|---|
| `server/pyproject.toml` | add the module dependency and editable path source, then `uv lock` |
| `server/app/schemas/<name>.py` | the Pydantic request/response model |
| `server/app/services/<name>.py` | `load(device)`, `is_ready()`, `analyze(...)`: a thin adapter that calls the module and validates the result |
| `server/app/routes/<name>.py` | the module's API endpoint; reuse `app/services/audio.py` when it needs audio uploads |
| `server/app/main.py` | one line in `MODULES` (startup loading, health) and one `include_router` |
| `server/Dockerfile` | copy the module's `pyproject.toml`, README and source |
| `web-client/` | add the assessment UI, types and API client |

Run `uv lock` from `server/` after adding the package. Nothing in `ml/phonemes/` changes.
