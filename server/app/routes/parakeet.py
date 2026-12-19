"""POST /api/parakeet/transcribe: transcript of a recording, with word timestamps."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.config import Settings, get_settings
from app.schemas.parakeet import Transcript
from app.services import audio
from app.services import parakeet as parakeet_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/parakeet", tags=["parakeet"])


@router.post("/transcribe", response_model=Transcript)
def transcribe(
    file: Annotated[UploadFile, File(description="recording: webm, wav, mp3 or m4a")],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Transcript:
    """Transcribe ``file`` with Parakeet.

    Declared without ``async`` on purpose: FastAPI runs it in a worker thread, so the decoding
    and the model never block the event loop.
    """
    try:
        extension = audio.check_format(file.filename, file.content_type)
        data = audio.read_upload(file, settings.max_upload_bytes)
        waveform = audio.decode(data, extension, settings.max_audio_seconds)
    except audio.AudioError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    try:
        return parakeet_service.transcribe(waveform)
    except Exception as e:
        logger.exception("transcription failed")
        raise HTTPException(status_code=500, detail="the transcription failed") from e
