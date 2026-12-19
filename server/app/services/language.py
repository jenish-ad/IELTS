"""Thin adapter between the API and the ``language`` ML module (vocabulary and grammar, graded by Gemini)."""

import language

from app.config import get_settings
from app.schemas.language import LanguageResult

NotConfiguredError = language.NotConfiguredError


def is_configured() -> bool:
    return bool(get_settings().gemini_api_key)


def load(device: str) -> None:
    """Set up the Gemini client from the settings; without an API key, grading stays off and startup goes on."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return
    language.load_models(
        device=device,
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
    )


def is_ready() -> bool:
    return language.models_loaded()


def analyze(transcript: str, question: str | None = None) -> LanguageResult:
    """No lock, unlike the local models: the work happens at Google, so requests may run side by side."""
    if not is_configured():
        raise NotConfiguredError("no Gemini API key: set GEMINI_API_KEY in .env")
    if not is_ready():
        load(get_settings().device)
    return LanguageResult.model_validate(language.analyze(transcript, question))
