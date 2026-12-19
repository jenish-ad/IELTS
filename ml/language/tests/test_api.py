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


class FakeClient:
    """Answers every request with ``text`` and remembers the requests."""

    def __init__(self, text):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)
        self.text = text

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)


@pytest.fixture
def fake_client():
    client = FakeClient(answer())
    with mock.patch.object(api, "_client", client), mock.patch.object(api, "_model_name", "fake-gemini"):
        yield client


@pytest.fixture
def no_client(monkeypatch):
    """No client set up and no Gemini settings in the environment."""
    for name in (api.API_KEY_ENV, api.MODEL_ENV, api.TIMEOUT_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api, "_client", None)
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
