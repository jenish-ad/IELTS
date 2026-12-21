import json
import os
from types import SimpleNamespace
from unittest import mock

import pytest

import language
from language import api
from language.prompt import build_prompt
from language.schema import Assessment


def answer(**grammar):
    """The JSON Gemini returns."""
    return json.dumps({
        "vocabulary": {
            "score": 6,
            "feedback": "You use everyday words well.",
            "strengths": ["bustling city"],
            "corrections": [{"original": "very big", "suggestion": "enormous", "explanation": "More precise."}],
        },
        "grammar": {"score": 7, "feedback": "Mostly accurate.", "strengths": [], "corrections": [], **grammar},
    })


class QuotaError(Exception):
    """Like ``google.genai.errors.ClientError`` for HTTP 429."""

    code = 429


class BusyError(Exception):
    """Like ``google.genai.errors.ServerError`` for HTTP 503 ("high demand")."""

    code = 503


class FlakyClient:
    """Raises each of ``errors`` once, then answers."""

    def __init__(self, *errors):
        self.calls = 0
        self.errors = list(errors)
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(text=answer())


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(api, "RETRY_DELAYS", (0, 0, 0))


class FakeClient:
    """Answers every request with ``text`` (or raises ``error``) and remembers the requests."""

    def __init__(self, text, error=None):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)
        self.text = text
        self.error = error

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


@pytest.fixture
def fake_client():
    client = FakeClient(answer())
    with mock.patch.object(api, "_clients", [client]), mock.patch.object(api, "_current", 0), \
            mock.patch.object(api, "_model_name", "fake-gemini"):
        yield client


@pytest.fixture
def fake_clients(monkeypatch):
    """Three keys: the first one's quota has run out."""
    clients = [FakeClient(answer(), error=QuotaError("quota")), FakeClient(answer()), FakeClient(answer())]
    monkeypatch.setattr(api, "_clients", clients)
    monkeypatch.setattr(api, "_current", 0)
    monkeypatch.setattr(api, "_model_name", "fake-gemini")
    return clients


@pytest.fixture
def no_client(monkeypatch):
    """No client set up and no Gemini settings in the environment."""
    for name in list(os.environ):
        if name in (api.API_KEY_ENV, api.MODEL_ENV, api.TIMEOUT_ENV) or api.EXTRA_KEY_ENV.match(name):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api, "_clients", [])
    monkeypatch.setattr(api, "_current", 0)
    monkeypatch.setattr(api, "_model_name", None)


def test_analyze(fake_client):
    result = language.analyze("I live in a very big city.", question="Where do you live?")
    assert result["vocabulary"]["score"] == 6
    assert result["vocabulary"]["corrections"][0]["suggestion"] == "enormous"
    assert result["grammar"] == {"score": 7, "feedback": "Mostly accurate.", "strengths": [], "corrections": []}
    assert result["model"] == "fake-gemini"
    json.dumps(result)  # JSON-serializable

    (call,) = fake_client.calls
    assert call["model"] == "fake-gemini"
    assert "Where do you live?" in call["contents"] and "very big city" in call["contents"]
    assert call["config"].response_schema is Assessment
    assert call["config"].response_mime_type == "application/json"


@pytest.mark.parametrize("transcript", ["", "   "])
def test_empty_transcript(fake_client, transcript):
    with pytest.raises(ValueError):
        language.analyze(transcript)
    assert fake_client.calls == []


def test_score_out_of_range_is_rejected(fake_client):
    fake_client.text = answer(score=11)
    with pytest.raises(ValueError):
        language.analyze("Hello there.")


@pytest.mark.parametrize("text", [None, "", "not json"])
def test_bad_answer_is_rejected(fake_client, text):
    fake_client.text = text
    with pytest.raises(ValueError):
        language.analyze("Hello there.")


def test_no_api_key(no_client):
    with pytest.raises(language.NotConfiguredError):
        language.load_models()
    with pytest.raises(language.NotConfiguredError):
        language.analyze("Hello there.")
    assert not language.models_loaded()


def test_load_models(no_client):
    language.load_models(device="cpu", api_key="test-key", model="gemini-test", timeout_seconds=5)
    assert language.models_loaded()
    assert api._model_name == "gemini-test"
    language.load_models(api_key="other-key", model="other")  # loads once
    assert api._model_name == "gemini-test"


def test_load_models_from_the_environment(no_client, monkeypatch):
    monkeypatch.setenv(api.API_KEY_ENV, "test-key")
    language.load_models()
    assert api._model_name == api.DEFAULT_MODEL


def test_load_models_with_several_keys(no_client):
    language.load_models(api_key=["key-1", " key-2 ", "", "key-1"])
    assert len(api._clients) == 2


def test_load_models_from_numbered_keys(no_client, monkeypatch):
    monkeypatch.setenv(api.API_KEY_ENV, "key-1")
    monkeypatch.setenv("GEMINI_API_KEY_3", "key-3")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-2")
    language.load_models()
    assert len(api._clients) == 3


def test_api_keys_from():
    environ = {"GEMINI_API_KEY_10": "j", "GEMINI_API_KEY": "a, b", "GEMINI_API_KEY_2": "c", "GEMINI_API_KEY_3": "",
               "GEMINI_API_KEY_X": "no", "OTHER": "no", "GEMINI_API_KEY_4": "a"}
    assert language.api_keys_from(environ) == ["a", "b", "c", "j"]
    assert language.api_keys_from({}) == []


def test_a_used_up_key_moves_to_the_next(fake_clients):
    first, second, third = fake_clients
    assert language.analyze("Hello there.")["vocabulary"]["score"] == 6
    assert (len(first.calls), len(second.calls), len(third.calls)) == (1, 1, 0)
    language.analyze("Hello again.")  # later requests start with the key that worked
    assert (len(first.calls), len(second.calls), len(third.calls)) == (1, 2, 0)


def test_every_key_used_up_raises_the_last_error(fake_clients):
    for client in fake_clients:
        client.error = QuotaError("quota")
    with pytest.raises(QuotaError):
        language.analyze("Hello there.")
    assert [len(c.calls) for c in fake_clients] == [1, 1, 1]


def test_other_errors_do_not_move_to_the_next_key(fake_clients):
    fake_clients[0].error = TimeoutError("slow")
    with pytest.raises(TimeoutError):
        language.analyze("Hello there.")
    assert [len(c.calls) for c in fake_clients] == [1, 0, 0]
    assert api._current == 0


def test_a_busy_model_is_asked_again(no_wait, monkeypatch):
    client = FlakyClient(BusyError("high demand"), BusyError("high demand"))
    monkeypatch.setattr(api, "_clients", [client])
    monkeypatch.setattr(api, "_current", 0)
    monkeypatch.setattr(api, "_model_name", "fake-gemini")
    assert language.analyze("Hello there.")["grammar"]["score"] == 7
    assert client.calls == 3


def test_a_model_busy_too_long_raises(no_wait, monkeypatch):
    client = FlakyClient(*[BusyError("high demand")] * 4)
    monkeypatch.setattr(api, "_clients", [client])
    monkeypatch.setattr(api, "_current", 0)
    monkeypatch.setattr(api, "_model_name", "fake-gemini")
    with pytest.raises(BusyError):
        language.analyze("Hello there.")
    assert client.calls == 1 + len(api.RETRY_DELAYS)


def test_errors_that_are_not_temporary_are_not_retried(no_wait, monkeypatch):
    client = FlakyClient(ValueError("bad request"))
    monkeypatch.setattr(api, "_clients", [client])
    monkeypatch.setattr(api, "_current", 0)
    monkeypatch.setattr(api, "_model_name", "fake-gemini")
    with pytest.raises(ValueError):
        language.analyze("Hello there.")
    assert client.calls == 1


def test_build_prompt():
    assert build_prompt(" I like tea. ") == "Transcript:\nI like tea."
    assert build_prompt("I like tea.", "Do you like tea? ") == "Question: Do you like tea?\n\nTranscript:\nI like tea."
    assert build_prompt("I like tea.", "  ") == "Transcript:\nI like tea."


@pytest.mark.skipif(not (os.environ.get("LANGUAGE_MODEL_TESTS") and os.environ.get(api.API_KEY_ENV)),
                    reason="set LANGUAGE_MODEL_TESTS=1 and GEMINI_API_KEY to call Gemini")
def test_real_gemini(no_client, monkeypatch):
    monkeypatch.setenv(api.API_KEY_ENV, os.environ[api.API_KEY_ENV])
    result = language.analyze(
        "I am living in Kathmandu since five years. It is very big city and there is many traffic, "
        "but I enjoy it because people is friendly.",
        question="Where do you live?",
    )
    assert 0 <= result["vocabulary"]["score"] <= 10
    assert 0 <= result["grammar"]["score"] <= 10
    assert result["grammar"]["corrections"], "the sample has obvious grammar errors"
