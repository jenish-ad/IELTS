# ML modules

Each folder here is one assessment of IELTS Speaking: `phonemes/` (pronunciation), `parakeet/`
(the transcript, with word timestamps), `language/` (vocabulary and grammar, scored 0-10 from the transcript by
Google Gemini) and `fluency/` (pauses, fillers, speech rate and repetitions, from the waveform and the
transcript). `band/` predicts the overall IELTS band from the other modules' results (XGBoost, trained on
band-labelled tests); it takes those results as input and never imports the modules. Modules are independent:
adding one never touches another.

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
├── pyproject.toml           # name = "ielts-vocabulary", its own dependencies (xgboost, ...), dev group with pytest
├── README.md                # what it measures, accuracy, how to retrain
├── src/vocabulary/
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
| `server/pyproject.toml` | add `"ielts-vocabulary"` to `dependencies` and `ielts-vocabulary = { path = "../ml/vocabulary", editable = true }` to `[tool.uv.sources]`, then `uv lock` |
| `server/app/schemas/vocabulary.py` | the Pydantic response model |
| `server/app/services/vocabulary.py` | `load(device)`, `is_ready()`, `analyze(...)`: a thin adapter that calls `vocabulary.analyze()` and validates the result into the schema |
| `server/app/routes/vocabulary.py` | `POST /api/vocabulary/analyze`; reuse `app/services/audio.py` for uploads |
| `server/app/main.py` | one line in `MODULES` (startup loading, health) and one `include_router` |
| `server/Dockerfile` | copy `ml/vocabulary/pyproject.toml`, `README.md` and `src/`, like `ml/phonemes` |
| `web-client/src/app/vocabulary/` and `web-client/src/components/vocabulary/` | the page and its components; types in `src/types/vocabulary.ts`, client function in `src/lib/api.ts`, an entry in `ASSESSMENTS` on the home page |

Run `uv lock` at the root after adding the package. Nothing in `ml/phonemes/` changes.
