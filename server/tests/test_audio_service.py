import io
import os
import tempfile
from unittest import mock

import numpy as np
import pytest
from app.services import audio
from conftest import needs_ffmpeg, wav_bytes


@pytest.mark.parametrize("filename, content_type, expected", [
    ("rec.webm", None, ".webm"),
    ("REC.WAV", "application/octet-stream", ".wav"),
    ("rec.mp3", "audio/mpeg", ".mp3"),
    ("rec.m4a", None, ".m4a"),
    ("blob", "audio/webm;codecs=opus", ".webm"),
    ("blob", "audio/mp4", ".m4a"),
    (None, "audio/x-wav", ".wav"),
])
def test_check_format(filename, content_type, expected):
    assert audio.check_format(filename, content_type) == expected


@pytest.mark.parametrize("filename, content_type", [("notes.txt", "text/plain"), ("video.avi", None), (None, None)])
def test_unsupported(filename, content_type):
    with pytest.raises(audio.UnsupportedFormat):
        audio.check_format(filename, content_type)


def test_read_upload_limit():
    upload = mock.Mock(file=io.BytesIO(b"x" * 3000))
    with pytest.raises(audio.TooLarge):
        audio.read_upload(upload, 2048)
    assert audio.read_upload(mock.Mock(file=io.BytesIO(b"x" * 2048)), 2048) == b"x" * 2048


@needs_ffmpeg
def test_decode_resamples_to_16k_mono():
    waveform = audio.decode(wav_bytes(seconds=0.5), ".wav")
    assert waveform.dtype == np.float32
    assert len(waveform) == pytest.approx(8000, abs=200)


@needs_ffmpeg
@pytest.mark.parametrize("data", [b"garbage", None])
def test_no_copy_left_on_disk(data):
    """The temporary file is removed after decoding, and after a failure too."""
    created = []
    real_mkstemp = tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.append(path)
        return fd, path

    with mock.patch("tempfile.mkstemp", tracking_mkstemp):
        if data is None:
            audio.decode(wav_bytes(seconds=0.2), ".wav")
        else:
            with pytest.raises(audio.Undecodable):
                audio.decode(data, ".wav")
    assert len(created) == 1
    assert not os.path.exists(created[0])
