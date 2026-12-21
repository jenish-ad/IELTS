from unittest import mock

import numpy as np
import pytest
from conftest import free_result, needs_ffmpeg, read_result, transcript, wav_bytes

ANALYZE = "app.services.phonemes.phonemes.analyze"
TRANSCRIBE = "app.services.parakeet.parakeet.analyze"
URL = "/api/phonemes/analyze"


@pytest.fixture(autouse=True)
def parakeet():
    """Parakeet's transcript of every recording, without the model."""
    with mock.patch(TRANSCRIBE, return_value=transcript()) as analyze:
        yield analyze


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": {"phonemes": False, "parakeet": False, "language": False, "fluency": True, "band": False}}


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
    assert analyze.call_args.kwargs["transcript"] == {
        "text": "Hello, world.", "words": [{k: w[k] for k in ("word", "start", "end", "confidence")}
                                           for w in transcript()["words"]]}
    assert body["transcript"]["text"] == "Hello, world."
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


@needs_ffmpeg
def test_parakeet_transcribes_once_and_its_words_reach_the_free_path(client, parakeet):
    with mock.patch(ANALYZE, return_value=free_result()) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")})
    assert response.status_code == 200, response.text
    parakeet.assert_called_once()
    assert [w["word"] for w in analyze.call_args.kwargs["transcript"]["words"]] == ["Hello,", "world."]
    assert response.json()["transcript"]["words"][1]["start"] == 0.56


@needs_ffmpeg
def test_transcription_failure_is_a_500(client, parakeet):
    parakeet.side_effect = RuntimeError("boom")
    with mock.patch(ANALYZE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")})
    assert response.status_code == 500
    analyze.assert_not_called()


def test_phonemes_load_without_the_word_recognizer():
    from app.services import phonemes as phoneme_service

    with mock.patch("app.services.phonemes.phonemes.load_models") as load:
        phoneme_service.load("cpu")
    load.assert_called_once_with(device="cpu", transcription=False)
