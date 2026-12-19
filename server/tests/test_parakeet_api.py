from unittest import mock

import numpy as np
import pytest
from conftest import needs_ffmpeg, transcript, wav_bytes

ANALYZE = "app.services.parakeet.parakeet.analyze"
URL = "/api/parakeet/transcribe"


@needs_ffmpeg
def test_transcribe(client):
    with mock.patch(ANALYZE, return_value=transcript()) as analyze:
        response = client.post(URL, files={"file": ("rec.wav", wav_bytes(), "audio/wav")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "Hello, world."
    assert body["words"][1] == {"word": "world.", "start": 0.56, "end": 0.96, "confidence": 0.91}
    (waveform,) = analyze.call_args.args
    assert waveform.dtype == np.float32 and waveform.ndim == 1
    assert len(waveform) == pytest.approx(16000, abs=200)


def test_unsupported_format(client):
    with mock.patch(ANALYZE) as analyze:
        response = client.post(URL, files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    analyze.assert_not_called()


def test_model_failure_is_a_500(client):
    with mock.patch("app.services.audio.decode", return_value=np.zeros(16000, dtype=np.float32)), \
            mock.patch(ANALYZE, side_effect=RuntimeError("boom")):
        response = client.post(URL, files={"file": ("rec.wav", b"RIFF", "audio/wav")})
    assert response.status_code == 500
    assert response.json() == {"detail": "the transcription failed"}


def test_models_are_not_loaded_when_preloading_is_off(client):
    with mock.patch("app.services.parakeet.parakeet.load_models") as load:
        client.get("/api/health")
    load.assert_not_called()
