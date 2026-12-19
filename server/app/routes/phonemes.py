"""POST /api/phonemes/analyze: pronunciation (phoneme) analysis of a recording."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.config import Settings, get_settings
from app.schemas.phonemes import PhonemeAnalysis
from app.services import audio
from app.services import parakeet as parakeet_service
from app.services import phonemes as phoneme_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/phonemes", tags=["phonemes"])


@router.post("/analyze", response_model=PhonemeAnalysis)
def analyze(
    file: Annotated[UploadFile, File(description="recording: webm, wav, mp3 or m4a")],
    settings: Annotated[Settings, Depends(get_settings)],
    expected_text: Annotated[str | None, Form(max_length=1000, description="the sentence that was read; "
                                                                             "leave out for free speech")] = None,
) -> PhonemeAnalysis:
    """Score the pronunciation of ``file``: against ``expected_text`` when given, as free speech otherwise.

    Parakeet transcribes the recording first; the pronunciation analysis uses its transcript
    and returns it as ``transcript``.

    Declared without ``async`` on purpose: FastAPI runs it in a worker thread, so the decoding
    and the models never block the event loop.
    """
    try:
        extension = audio.check_format(file.filename, file.content_type)
        data = audio.read_upload(file, settings.max_upload_bytes)
        waveform = audio.decode(data, extension, settings.max_audio_seconds)
    except audio.AudioError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    try:
        transcript = parakeet_service.transcribe(waveform)
        return phoneme_service.analyze(waveform, expected_text, transcript)
    except Exception as e:
        logger.exception("phoneme analysis failed")
        raise HTTPException(status_code=500, detail="the analysis failed") from e
