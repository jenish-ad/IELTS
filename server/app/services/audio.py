"""Uploaded recording -> 16 kHz mono float32 waveform. Shared by every assessment module.

ffmpeg decodes every accepted format (webm/opus from Chrome and Firefox, mp4/m4a from
Safari, wav, mp3). It reads the upload from a temporary file that is removed as soon as
it is decoded, whatever happens: no copy of a recording stays on disk.
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
from fastapi import UploadFile

SAMPLE_RATE = 16000
CHUNK = 1024 * 1024

EXTENSIONS = {".webm", ".wav", ".mp3", ".m4a"}
CONTENT_TYPES = {
    "audio/webm": ".webm", "video/webm": ".webm",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/vnd.wave": ".wav",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a", "video/mp4": ".m4a",
}


class AudioError(Exception):
    """A recording that cannot be used; ``status_code`` is the HTTP status to answer with."""

    status_code = 422


class UnsupportedFormat(AudioError):
    status_code = 415


class TooLarge(AudioError):
    status_code = 413


class Undecodable(AudioError):
    status_code = 422


def check_format(filename: str | None, content_type: str | None) -> str:
    """The file extension to decode the upload as, from its name or else its content type."""
    extension = os.path.splitext(filename or "")[1].lower()
    if extension in EXTENSIONS:
        return extension
    base_type = (content_type or "").split(";")[0].strip().lower()
    if base_type in CONTENT_TYPES:
        return CONTENT_TYPES[base_type]
    raise UnsupportedFormat(f"unsupported audio format ({filename or 'no name'}, {content_type or 'no type'}): "
                            "send webm, wav, mp3 or m4a")


def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """The bytes of ``upload``, refusing anything larger than ``max_bytes``."""
    chunks, size = [], 0
    while chunk := upload.file.read(CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise TooLarge(f"the recording is larger than {max_bytes // (1024 * 1024)} MB")
        chunks.append(chunk)
    if not size:
        raise Undecodable("the recording is empty")
    return b"".join(chunks)


def decode(data: bytes, extension: str, max_seconds: float | None = None) -> np.ndarray:
    """Decode audio bytes to a 16 kHz mono float32 waveform with ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not installed")
    fd, path = tempfile.mkstemp(suffix=extension, prefix="ielts-upload-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-"],
            capture_output=True, check=False, timeout=120,
        )
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if result.returncode != 0:
        raise Undecodable("the recording could not be decoded")
    waveform = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if not len(waveform):
        raise Undecodable("the recording holds no audio")
    if max_seconds is not None and len(waveform) > max_seconds * SAMPLE_RATE:
        raise Undecodable(f"the recording is longer than {max_seconds:g} seconds")
    return waveform
