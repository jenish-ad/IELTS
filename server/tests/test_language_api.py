from unittest import mock

import language
import pytest

from app.config import Settings
from app.services import language as language_service

ANALYZE = "app.services.language.language.analyze"
CONFIGURED = "app.services.language.is_configured"
URL = "/api/language/analyze"


def language_result():
    """What language.analyze returns."""
    return {
        "vocabulary": {
            "score": 6,
            "feedback": "You use everyday words well.",
            "strengths": ["bustling city"],
            "corrections": [{"original": "very big", "suggestion": "enormous", "explanation": "More precise."}],
        },
        "grammar": {"score": 7, "feedback": "Mostly accurate.", "strengths": [], "corrections": []},
        "model": "gemini-test",
    }


@pytest.fixture
def ready():
    """Grading configured and its client set up."""
    with mock.patch(CONFIGURED, return_value=True), mock.patch("app.services.language.language.models_loaded",
                                                                return_value=True):
        yield


def test_analyze(client, ready):
    with mock.patch(ANALYZE, return_value=language_result()) as analyze:
        response = client.post(URL, json={"transcript": "I live in a very big city.", "question": "Where do you live?"})
    assert response.status_code == 200, response.text
    assert response.json() == language_result()
    analyze.assert_called_once_with("I live in a very big city.", "Where do you live?")


def test_not_configured_is_a_503(client):
    with mock.patch(CONFIGURED, return_value=False), mock.patch(ANALYZE) as analyze:
        response = client.post(URL, json={"transcript": "Hello there."})
    assert response.status_code == 503
    analyze.assert_not_called()


@pytest.mark.parametrize("transcript", ["", "   "])
def test_empty_transcript_is_a_422(client, ready, transcript):
    with mock.patch(ANALYZE) as analyze:
        assert client.post(URL, json={"transcript": transcript}).status_code == 422
    analyze.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("bad answer"), RuntimeError("quota exceeded")])
def test_module_failure_is_a_502(client, ready, error):
    with mock.patch(ANALYZE, side_effect=error):
        response = client.post(URL, json={"transcript": "Hello there."})
    assert response.status_code == 502
    assert response.json() == {"detail": "the grading service failed"}


class GeminiError(Exception):
    def __init__(self, code):
        super().__init__(f"{code} from Gemini")
        self.code = code


@pytest.mark.parametrize("code, detail", [
    (503, "Gemini is overloaded right now, try again in a minute"),
    (429, "every Gemini API key is out of quota, try again later"),
])
def test_gemini_errors_say_what_happened(client, ready, code, detail):
    with mock.patch(ANALYZE, side_effect=GeminiError(code)):
        response = client.post(URL, json={"transcript": "Hello there."})
    assert response.status_code == 502
    assert response.json() == {"detail": detail}


def test_invalid_result_is_a_502(client, ready):
    result = language_result()
    result["grammar"]["score"] = 11
    with mock.patch(ANALYZE, return_value=result):
        assert client.post(URL, json={"transcript": "Hello there."}).status_code == 502


def test_load_passes_the_settings():
    settings = Settings(_env_file=None, gemini_api_key="key", gemini_model="gemini-test", gemini_timeout_seconds=5)
    with mock.patch("app.services.language.get_settings", return_value=settings), \
            mock.patch.object(language, "load_models") as load:
        language_service.load("cpu")
    load.assert_called_once_with(device="cpu", api_key=["key"], model="gemini-test", timeout_seconds=5)


def test_numbered_keys_follow_the_first(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_3", "key-3")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-2, key-1")
    settings = Settings(_env_file=None, gemini_api_key="key-1")
    assert settings.gemini_api_keys == ["key-1", "key-2", "key-3"]


def test_load_without_a_key_does_nothing():
    with mock.patch("app.services.language.get_settings", return_value=Settings(_env_file=None, gemini_api_key="")), \
            mock.patch.object(language, "load_models") as load:
        language_service.load("cpu")
    load.assert_not_called()
