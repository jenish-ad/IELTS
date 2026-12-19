"""Settings, read from the environment or from the repository's root ``.env`` (see ``.env.example`` there)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


#: ``.env`` at the repository root, shared by the server and the web client. Absent in the Docker image,
#: where docker-compose passes the variables instead.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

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
    #: Gemini API key (https://aistudio.google.com/apikey) of the vocabulary and grammar grading. Empty turns it off.
    gemini_api_key: str = ""
    #: Gemini model that grades the transcripts.
    gemini_model: str = "gemini-3.5-flash-lite"
    #: Longest wait for Gemini's answer, in seconds.
    gemini_timeout_seconds: float = 60.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
