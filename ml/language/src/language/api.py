"""Public entry points of the module: :func:`load_models` and :func:`analyze`.

There is no local model: the transcript goes to Google Gemini, which answers in JSON following
:class:`language.schema.Assessment` (structured output). :func:`load_models` only sets up the API client.
"""

import logging
import os
import threading

from .prompt import SYSTEM_PROMPT, build_prompt
from .schema import Assessment

logger = logging.getLogger(__name__)

#: Gemini model; ``$GEMINI_MODEL`` or the ``model`` argument of :func:`load_models` picks another one.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 60.0
API_KEY_ENV = "GEMINI_API_KEY"
MODEL_ENV = "GEMINI_MODEL"
TIMEOUT_ENV = "GEMINI_TIMEOUT_SECONDS"
#: Low temperature: the same answer should get the same scores.
TEMPERATURE = 0.2

_client = None
_model_name = None
_lock = threading.Lock()


class NotConfiguredError(RuntimeError):
    """No Gemini API key was given."""


def load_models(device=None, api_key=None, model=None, timeout_seconds=None):
    """Set up the Gemini client once.

    ``device`` is accepted for the module contract and ignored: the model runs at Google. ``api_key``,
    ``model`` and ``timeout_seconds`` default to ``$GEMINI_API_KEY``, ``$GEMINI_MODEL`` (else
    :data:`DEFAULT_MODEL`) and ``$GEMINI_TIMEOUT_SECONDS`` (else 60). Raises :class:`NotConfiguredError`
    without an API key. Without this call the client is set up on the first :func:`analyze`.
    """
    global _client, _model_name
    with _lock:
        if _client is not None:
            return
        api_key = api_key or os.environ.get(API_KEY_ENV)
        if not api_key:
            raise NotConfiguredError(f"no Gemini API key: set {API_KEY_ENV}")
        timeout = float(timeout_seconds or os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT_SECONDS)
        from google import genai
        from google.genai import types

        _client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout * 1000)))
        _model_name = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
    logger.info("language: grading with %s", _model_name)


def models_loaded():
    """True once :func:`load_models` has set up the client."""
    return _client is not None


def analyze(transcript, question=None):
    """Score the vocabulary and the grammar of a transcript, 0-10 each. Returns a JSON-serializable dict:

    - ``vocabulary`` and ``grammar``, each with ``score`` (0-10), ``feedback`` (two or three sentences
      to the candidate), ``strengths`` (phrases quoted from the transcript) and ``corrections`` (at most
      five, each with ``original``, ``suggestion`` and ``explanation``);
    - ``model``: the Gemini model that graded.

    ``question`` is the question the candidate answered, when known: it lets Gemini judge relevance of
    the vocabulary. Raises ``ValueError`` on an empty transcript or an invalid answer, and the
    ``google.genai`` errors on an API failure.
    """
    if not transcript or not transcript.strip():
        raise ValueError("the transcript is empty")
    load_models()
    from google.genai import types

    response = _client.models.generate_content(
        model=_model_name,
        contents=build_prompt(transcript, question),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=Assessment,
            temperature=TEMPERATURE,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned no answer")
    assessment = Assessment.model_validate_json(response.text)  # raises ValueError on a bad answer
    return {**assessment.model_dump(), "model": _model_name}
