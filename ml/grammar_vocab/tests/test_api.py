import json
from unittest import mock

import pytest

from grammar_vocab import GeminiConfigurationError, GeminiProviderError, analyze
from grammar_vocab.api import CriterionScores


def response_json():
    return {
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({
                        "grammar_score": 6.5,
                        "vocabulary_score": 7,
                        "grammar_feedback": "Uses several complex forms with some errors.",
                        "vocabulary_feedback": "Uses a good range of topic vocabulary.",
                        "grammar_strengths": ["Uses subordinate clauses."],
                        "grammar_improvements": ["Check article use."],
                        "vocabulary_strengths": ["Uses precise topic words."],
                        "vocabulary_improvements": ["Avoid repeating key nouns."],
                    }),
                }],
            },
        }],
    }


def test_gemini_assessment_and_missing_predictor():
    response = mock.MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps(response_json()).encode()
    with mock.patch("grammar_vocab.api.urlopen", return_value=response) as urlopen, \
            mock.patch("grammar_vocab.api.predictor.models_loaded", return_value=False):
        result = analyze(
            "I have lived here for five years and enjoy the lively culture.",
            pronunciation_error_rate=0.12,
            api_key="secret",
        )

    request = urlopen.call_args.args[0]
    request_body = json.loads(request.data)
    assert request.method == "POST"
    assert request_body["contents"][0]["parts"][0]["text"].startswith("I have lived")
    assert request_body["generationConfig"]["responseMimeType"] == "application/json"
    assert result["grammar_score"] == 6.5
    assert result["vocabulary_score"] == 7
    assert result["predicted_band"] is None
    assert "not been trained" in result["prediction_unavailable_reason"]


def test_predicts_only_when_rate_and_model_are_available():
    response = mock.MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps(response_json()).encode()
    with mock.patch("grammar_vocab.api.urlopen", return_value=response), \
            mock.patch("grammar_vocab.api.predictor.models_loaded", return_value=True), \
            mock.patch("grammar_vocab.api.predictor.predict_band_score", return_value=6.5) as predict:
        result = analyze("I have lived here for five years and enjoy the lively culture.", 0.12, "secret")

    predict.assert_called_once_with(0.12, 6.5, 7.0)
    assert result["predicted_band"] == 6.5
    assert result["prediction_unavailable_reason"] is None


def test_missing_api_key_is_explicit():
    with pytest.raises(GeminiConfigurationError):
        analyze("A sufficiently long candidate answer to be assessed.")


def test_invalid_gemini_payload_is_rejected():
    invalid_result = {
        "grammar_score": 10,
        "vocabulary_score": 7,
        "grammar_feedback": "Uses several complex forms with some errors.",
        "vocabulary_feedback": "Uses a good range of topic vocabulary.",
        "grammar_strengths": ["Uses subordinate clauses."],
        "grammar_improvements": ["Check article use."],
        "vocabulary_strengths": ["Uses precise topic words."],
        "vocabulary_improvements": ["Avoid repeating key nouns."],
    }
    invalid_response = {
        "candidates": [{
            "content": {"parts": [{"text": json.dumps(invalid_result)}]},
        }],
    }
    response = mock.MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps(invalid_response).encode()
    with mock.patch("grammar_vocab.api.urlopen", return_value=response), pytest.raises(GeminiProviderError):
        analyze("A sufficiently long candidate answer to be assessed.", api_key="secret")


def test_score_validation_limits_band_values():
    with pytest.raises(ValueError):
        CriterionScores.model_validate({**json.loads(response_json()["candidates"][0]["content"]["parts"][0]["text"]),
                                        "grammar_score": 10})
