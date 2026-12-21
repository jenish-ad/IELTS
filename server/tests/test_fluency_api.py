import json
from unittest import mock

import numpy as np
import pytest
from conftest import needs_ffmpeg, transcript, wav_bytes

TRANSCRIBE = "app.services.parakeet.parakeet.analyze"
URL = "/api/fluency/analyze"


@needs_ffmpeg
def test_analyze(client):
    """Parakeet is mocked; the fluency module itself runs on the decoded recording."""
    with mock.patch(TRANSCRIBE, return_value=transcript()):
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")}, data={"part": "2"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0 <= body["score"] <= 1
    assert body["reliable"] is False
    assert body["features"]["word_count"] == 2
    assert body["features"]["part2_coverage"] == pytest.approx(0.88 / 120, abs=0.001)
    assert "part2_coverage" in body["subscores"]
    assert body["transcript"]["text"] == "Hello, world."


def test_no_speech_gives_no_score(client):
    empty = {"text": "", "words": [], "duration": 1.0, "model": "fake"}
    with mock.patch("app.services.audio.decode", return_value=np.zeros(16000, dtype=np.float32)), \
            mock.patch(TRANSCRIBE, return_value=empty):
        response = client.post(URL, files={"file": ("rec.wav", b"RIFF", "audio/wav")})
    assert response.status_code == 200, response.text
    assert response.json()["score"] is None and response.json()["features"] is None


def test_bad_part(client):
    with mock.patch(TRANSCRIBE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")}, data={"part": "4"})
    assert response.status_code == 422
    analyze.assert_not_called()


def test_unsupported_format(client):
    response = client.post(URL, files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_failure_is_a_500(client):
    with mock.patch("app.services.audio.decode", return_value=np.zeros(16000, dtype=np.float32)), \
            mock.patch(TRANSCRIBE, side_effect=RuntimeError("boom")):
        response = client.post(URL, files={"file": ("rec.wav", b"RIFF", "audio/wav")})
    assert response.status_code == 500


@needs_ffmpeg
def test_given_transcript_is_not_transcribed_again(client):
    with mock.patch(TRANSCRIBE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")},
                               data={"transcript": json.dumps(transcript())})
    assert response.status_code == 200, response.text
    analyze.assert_not_called()
    assert response.json()["features"]["word_count"] == 2


def test_invalid_transcript(client):
    with mock.patch(TRANSCRIBE) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")},
                               data={"transcript": '{"text": "hi"}'})
    assert response.status_code == 422
    analyze.assert_not_called()
