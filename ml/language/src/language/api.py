"""Public entry points of the module: :func:`load_models` and :func:`analyze`.

There is no local model: the transcript goes to Google Gemini, which answers in JSON following
:class:`language.schema.Assessment` (structured output). :func:`load_models` only sets up the API client.
"""

import logging
import os
import re
import threading
import time

from .prompt import SYSTEM_PROMPT, build_prompt
from .schema import Assessment

logger = logging.getLogger(__name__)

#: Gemini model; ``$GEMINI_MODEL`` or the ``model`` argument of :func:`load_models` picks another one.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 60.0
API_KEY_ENV = "GEMINI_API_KEY"
#: More keys, each from its own Google project (the free quota is per project): GEMINI_API_KEY_2, _3, ...
EXTRA_KEY_ENV = re.compile(r"^GEMINI_API_KEY_(\d+)$")
MODEL_ENV = "GEMINI_MODEL"
TIMEOUT_ENV = "GEMINI_TIMEOUT_SECONDS"
#: Waits before sending a request again after a temporary Gemini error (:data:`TRANSIENT_CODES`).
RETRY_DELAYS = (1.0, 3.0, 6.0)
#: HTTP codes of temporary Gemini errors, e.g. 503 "This model is currently experiencing high demand".
TRANSIENT_CODES = frozenset({500, 502, 503, 504})
#: Low temperature: the same answer should get the same scores.
TEMPERATURE = 0.2

#: One client per API key; :func:`analyze` moves to the next one when a key's quota runs out (HTTP 429).
_clients = []
_current = 0
_model_name = None
_lock = threading.Lock()


class NotConfiguredError(RuntimeError):
    """No Gemini API key was given."""


def api_keys_from(environ=None):
    """``GEMINI_API_KEY`` then ``GEMINI_API_KEY_2``, ``_3``, ... of ``environ`` (default ``os.environ``).

    Each value may also hold several keys separated by commas. Empty values and repeats are dropped.
    """
    environ = os.environ if environ is None else environ
    numbered = sorted((int(m.group(1)), name) for name in environ if (m := EXTRA_KEY_ENV.match(name)))
    return split_keys([environ.get(API_KEY_ENV)] + [environ[name] for _, name in numbered])


def split_keys(values):
    """The keys in ``values`` (strings, each maybe comma-separated), in order, without blanks or repeats."""
    keys = []
    for value in values:
        for key in (value or "").split(","):
            if key.strip() and key.strip() not in keys:
                keys.append(key.strip())
    return keys


def load_models(device=None, api_key=None, model=None, timeout_seconds=None):
    """Set up the Gemini clients once.

    ``device`` is accepted for the module contract and ignored: the model runs at Google. ``api_key`` is
    one key, a comma-separated string or a list of keys; it defaults to :func:`api_keys_from` the
    environment. When a key's quota runs out, :func:`analyze` goes on with the next. ``model`` and
    ``timeout_seconds`` default to ``$GEMINI_MODEL`` (else :data:`DEFAULT_MODEL`) and
    ``$GEMINI_TIMEOUT_SECONDS`` (else 60). Raises :class:`NotConfiguredError` without an API key.
    Without this call the clients are set up on the first :func:`analyze`.
    """
    global _clients, _current, _model_name
    with _lock:
        if _clients:
            return
        keys = split_keys([api_key] if isinstance(api_key, str) or api_key is None else api_key)
        keys = keys or api_keys_from()
        if not keys:
            raise NotConfiguredError(f"no Gemini API key: set {API_KEY_ENV}")
        timeout = float(timeout_seconds or os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT_SECONDS)
        from google import genai
        from google.genai import types

        options = types.HttpOptions(timeout=int(timeout * 1000))
        _clients = [genai.Client(api_key=key, http_options=options) for key in keys]
        _current = 0
        _model_name = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
    logger.info("language: grading with %s (%d API key%s)", _model_name, len(keys), "" if len(keys) == 1 else "s")


def models_loaded():
    """True once :func:`load_models` has set up the clients."""
    return bool(_clients)


def is_quota_error(error):
    """True for Gemini's HTTP 429 (RESOURCE_EXHAUSTED): the key's quota ran out."""
    return getattr(error, "code", None) == 429


def is_transient_error(error):
    """True for a temporary Gemini error (overloaded or down) worth sending again: :data:`TRANSIENT_CODES`."""
    return getattr(error, "code", None) in TRANSIENT_CODES


def _generate(contents, config):
    """One request, moved to the next API key when a key's quota runs out (later requests start with it)."""
    global _current
    for attempt in range(len(_clients)):
        index = _current
        try:
            return _clients[index].models.generate_content(model=_model_name, contents=contents, config=config)
        except Exception as error:
            if not is_quota_error(error) or attempt == len(_clients) - 1:
                raise
            with _lock:
                if _current == index:  # another thread may have moved on already
                    _current = (index + 1) % len(_clients)
            logger.warning("language: quota of Gemini API key %d of %d ran out, trying key %d",
                           index + 1, len(_clients), _current + 1)


def analyze(transcript, question=None):
    """Score the vocabulary and the grammar of a transcript, 0-10 each. Returns a JSON-serializable dict:

    - ``vocabulary`` and ``grammar``, each with ``score`` (0-10), ``feedback`` (two or three sentences
      to the candidate), ``strengths`` (phrases quoted from the transcript) and ``corrections`` (at most
      five, each with ``original``, ``suggestion`` and ``explanation``);
    - ``model``: the Gemini model that graded.

    ``question`` is the question the candidate answered, when known: it lets Gemini judge relevance of
    the vocabulary. When a key's quota runs out (HTTP 429), the request is sent again with the next key,
    which later requests then start with; after a temporary error (:func:`is_transient_error`, such as 503
    "high demand") it is sent again after each of :data:`RETRY_DELAYS`. Raises ``ValueError`` on an empty
    transcript or an invalid answer, and the ``google.genai`` errors on an API failure.
    """
    if not transcript or not transcript.strip():
        raise ValueError("the transcript is empty")
    load_models()
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=Assessment,
        temperature=TEMPERATURE,
    )
    contents = build_prompt(transcript, question)
    for delay in (*RETRY_DELAYS, None):
        try:
            response = _generate(contents, config)
            break
        except Exception as error:
            if delay is None or not is_transient_error(error):
                raise
            logger.warning("language: Gemini answered %s, sending again in %.0f s", error.code, delay)
            time.sleep(delay)
    if not response.text:
        raise ValueError("Gemini returned no answer")
    assessment = Assessment.model_validate_json(response.text)  # raises ValueError on a bad answer
    return {**assessment.model_dump(), "model": _model_name}
