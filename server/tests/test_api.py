from unittest import mock

import numpy as np
import pytest
from conftest import free_result, needs_ffmpeg, read_result, wav_bytes

ANALYZE = "app.services.phonemes.phonemes.analyze"
URL = "/api/phonemes/analyze"


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": {"phonemes": False, "grammar_vocab": False}}


def test_grammar_vocabulary_scores_and_optional_band_prediction(client, settings):
    settings.gemini_api_key = "test-key"
    result = {
        "grammar_score": 6.5,
        "vocabulary_score": 7.0,
        "grammar_feedback": "Uses a range of structures.",
        "vocabulary_feedback": "Uses relevant topic vocabulary.",
        "grammar_strengths": ["Uses subordinate clauses."],
        "grammar_improvements": ["Check articles."],
        "vocabulary_strengths": ["Uses precise words."],
        "vocabulary_improvements": ["Avoid repetition."],
        "predicted_band": 6.5,
        "prediction_unavailable_reason": None,
    }
    with mock.patch("app.services.grammar_vocab.grammar_vocab.analyze", return_value=result) as analyze:
        response = client.post(
            "/api/grammar-vocab/analyze",
            json={"transcript": "I have lived here for five years and enjoy the lively culture.",
                  "pronunciation_error_rate": 0.12},
        )
    assert response.status_code == 200, response.text
    assert response.json()["predicted_band"] == 6.5
    assert analyze.call_args.kwargs["pronunciation_error_rate"] == 0.12


def test_grammar_vocabulary_requires_gemini_key(client):
    response = client.post(
        "/api/grammar-vocab/analyze",
        json={"transcript": "I have lived here for five years and enjoy the lively culture."},
    )
    assert response.status_code == 503


def test_grammar_vocabulary_rejects_negative_phoneme_error_rate(client):
    response = client.post(
        "/api/grammar-vocab/analyze",
        json={"transcript": "I have lived here for five years and enjoy the lively culture.",
              "pronunciation_error_rate": -0.1},
    )
    assert response.status_code == 422


def test_models_are_not_loaded_when_preloading_is_off(client):
    with mock.patch("app.services.phonemes.phonemes.load_models") as load:
        client.get("/api/health")
    load.assert_not_called()


@needs_ffmpeg
def test_read_sentence(client):
    with mock.patch(ANALYZE, return_value=read_result()) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")},
                               data={"expected_text": "hello world"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "read"
    assert body["scores"]["total"] == 74.0
    assert body["words_with_errors"] == ["world"]
    assert body["words"][1]["phones"][0]["heard"] == "ɔ"
    waveform, text = analyze.call_args.args
    assert text == "hello world"
    assert waveform.dtype == np.float32 and waveform.ndim == 1
    assert len(waveform) == pytest.approx(16000, abs=200)  # 1 s at 44.1 kHz resampled to 16 kHz


@needs_ffmpeg
def test_free_speech_without_text(client):
    with mock.patch(ANALYZE, return_value=free_result()) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "free"
    assert body["unclear_words"] == ["hello"]
    assert body["reliable"] is False
    assert analyze.call_args.args[1] is None


def test_unsupported_format(client):
    with mock.patch(ANALYZE) as analyze:
        response = client.post(URL, files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    analyze.assert_not_called()


def test_content_type_is_enough_without_an_extension(client):
    with mock.patch("app.services.audio.decode", return_value=np.zeros(16000, dtype=np.float32)) as decode, \
            mock.patch(ANALYZE, return_value=free_result()):
        response = client.post(URL, files={"file": ("blob", b"data", "audio/webm;codecs=opus")})
    assert response.status_code == 200, response.text
    assert decode.call_args.args[1] == ".webm"


def test_too_large(client, settings):
    settings.max_upload_mb = 0.001  # about 1 kB
    with mock.patch(ANALYZE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", b"x" * 5000, "audio/wav")})
    assert response.status_code == 413
    analyze.assert_not_called()


def test_empty_file(client):
    response = client.post(URL, files={"file": ("rec.wav", b"", "audio/wav")})
    assert response.status_code == 422


@needs_ffmpeg
def test_undecodable_file(client):
    with mock.patch(ANALYZE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", b"not audio at all", "audio/wav")})
    assert response.status_code == 422
    analyze.assert_not_called()


@needs_ffmpeg
def test_too_long(client, settings):
    settings.max_audio_seconds = 0.5
    response = client.post(URL, files={"file": ("rec.wav", wav_bytes(seconds=1.0), "audio/wav")})
    assert response.status_code == 422
    assert "longer than" in response.json()["detail"]


@needs_ffmpeg
def test_analysis_failure_is_a_500_without_details(client):
    with mock.patch(ANALYZE, side_effect=RuntimeError("CUDA out of memory")):
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")})
    assert response.status_code == 500
    assert response.json() == {"detail": "the analysis failed"}


def test_text_too_long(client):
    response = client.post(URL, files={"file": ("rec.wav", b"x", "audio/wav")}, data={"expected_text": "a" * 1001})
    assert response.status_code == 422


def test_cors(client):
    response = client.options(URL, headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    response = client.options(URL, headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers
