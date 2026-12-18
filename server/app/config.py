"""Settings, read from the environment or from ``server/.env`` (see ``.env.example``)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    #: Interface and port ``server.py`` listens on.
    host: str = "127.0.0.1"
    port: int = 8000
    #: Torch device of the ML models: ``auto`` (CUDA when available), ``cpu``, ``cuda``, ``cuda:1``, ``mps``.
    device: str = "auto"
    #: Origins allowed to call the API from a browser, comma-separated.
    cors_origins: str = "http://localhost:3000"
    #: Largest accepted upload, in megabytes.
    max_upload_mb: float = 20.0
    #: Longest accepted recording, in seconds.
    max_audio_seconds: float = 180.0
    #: Load the models at startup. ``false`` loads them on the first request (tests, quick restarts).
    preload_models: bool = True
    #: Gemini API key for transcript-based grammar and vocabulary evaluation.
    gemini_api_key: str | None = None
    #: Gemini model used for the grammar and vocabulary evaluation.
    gemini_model: str = "gemini-2.5-flash"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
