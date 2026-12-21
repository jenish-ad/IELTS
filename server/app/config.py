"""Settings, read from the environment or from the repository's root ``.env`` (see ``.env.example`` there)."""

import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


#: ``.env`` at the repository root, shared by the server and the web client. Absent in the Docker image,
#: where docker-compose passes the variables instead.
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"
#: Extra Gemini keys, each from its own Google project (the free quota is per project).
EXTRA_GEMINI_KEY = re.compile(r"^GEMINI_API_KEY_(\d+)$", re.IGNORECASE)


class Settings(BaseSettings):
    #: ``extra="allow"`` keeps the .env entries without a field, such as ``GEMINI_API_KEY_2``, in ``model_extra``.
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="allow")

    #: Interface and port ``server.py`` listens on.
    host: str = "127.0.0.1"
    port: int = 8000
    #: Device of the ML models (torch for phonemes, ONNX Runtime for parakeet): ``auto`` (CUDA when available), ``cpu``, ``cuda``, ``cuda:1``, ``mps``.
    device: str = "auto"
    #: Origins allowed to call the API from a browser, comma-separated.
    cors_origins: str = "http://localhost:3000"
    #: Largest accepted upload, in megabytes.
    max_upload_mb: float = 20.0
    #: Longest accepted recording, in seconds.
    max_audio_seconds: float = 180.0
    #: Load the models at startup. ``false`` loads them on the first request (tests, quick restarts).
    preload_models: bool = True
    #: Phone recognizer: a fine-tuned checkpoint folder (relative paths are from the repository root).
    #: Empty uses the original ``facebook/wav2vec2-lv-60-espeak-cv-ft``.
    phonemes_phone_model: str = ""
    #: Word model and scorers trained for that recognizer (same rules). Empty uses the shipped ones,
    #: which were trained on the original recognizer.
    phonemes_weights_dir: str = ""
    #: Gemini API key (https://aistudio.google.com/apikey) of the vocabulary and grammar grading. Empty turns it off.
    #: More keys go in ``GEMINI_API_KEY_2``, ``_3``, ...: see :attr:`gemini_api_keys`.
    gemini_api_key: str = ""
    #: Gemini model that grades the transcripts.
    gemini_model: str = "gemini-3.5-flash-lite"
    #: Longest wait for Gemini's answer, in seconds.
    gemini_timeout_seconds: float = 60.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def gemini_api_keys(self) -> list[str]:
        """``GEMINI_API_KEY`` then ``GEMINI_API_KEY_2``, ``_3``, ... (from .env or the environment), in order.

        Grading moves to the next key when one's quota runs out. Blank values and repeats are dropped.
        """
        found = {name.upper(): value for name, value in (self.model_extra or {}).items()}
        found.update({name.upper(): value for name, value in os.environ.items()})
        numbered = sorted((int(m.group(1)), name) for name in found if (m := EXTRA_GEMINI_KEY.match(name)))
        keys: list[str] = []
        for value in [self.gemini_api_key] + [str(found[name] or "") for _, name in numbered]:
            for key in value.split(","):
                if key.strip() and key.strip() not in keys:
                    keys.append(key.strip())
        return keys

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    def phonemes_environment(self) -> dict[str, str]:
        """``PHONEMES_PHONE_MODEL`` / ``PHONEMES_WEIGHTS_DIR`` for the ``phonemes`` module, paths made absolute.

        The module reads them from the process environment, which a ``.env`` file does not reach.
        """
        env = {}
        for name, value in (("PHONEMES_PHONE_MODEL", self.phonemes_phone_model),
                            ("PHONEMES_WEIGHTS_DIR", self.phonemes_weights_dir)):
            if value.strip():
                path = Path(value.strip()).expanduser()
                env[name] = str(path if path.is_absolute() else REPO_ROOT / path)
        return env


@lru_cache
def get_settings() -> Settings:
    return Settings()
