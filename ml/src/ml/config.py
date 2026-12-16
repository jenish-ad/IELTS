import os
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = ML_DIR.parent
MODEL_ARTIFACTS_DIR = (
    Path(os.environ.get("IELTS_MODEL_ARTIFACTS_DIR") or ML_DIR / "model_artifacts")
    .expanduser()
    .resolve()
)
