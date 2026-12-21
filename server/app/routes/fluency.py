"""POST /api/fluency/analyze: fluency (pauses, fillers, speed, repetitions) of a recording, scored 0-1."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas.fluency import FluencyAnalysis
from app.schemas.parakeet import Transcript
from app.services import audio
from app.services import fluency as fluency_service
from app.services import parakeet as parakeet_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/fluency", tags=["fluency"])


@router.post("/analyze", response_model=FluencyAnalysis)
def analyze(
    file: Annotated[UploadFile, File(description="recording of one answer: webm, wav, mp3 or m4a")],
    settings: Annotated[Settings, Depends(get_settings)],
    part: Annotated[int | None, Form(ge=1, le=3, description="IELTS Speaking part; 2 adds the long-turn "
                                                             "coverage measure")] = None,
    transcript: Annotated[str | None, Form(max_length=2_000_000, description="Parakeet's transcript of this "
                                           "recording as JSON (the `transcript` of a pronunciation result); "
                                           "leave out to transcribe here")] = None,
) -> FluencyAnalysis:
    """Measure the fluency of ``file``. Parakeet transcribes it first, unless ``transcript`` already gives its
    words (the speaking test sends the one from the pronunciation analysis, so no answer is transcribed twice).
    The result returns the transcript it used.

    Declared without ``async`` on purpose: FastAPI runs it in a worker thread, so the decoding
    and the model never block the event loop.
    """
    given = None
    if transcript is not None:
        try:
            given = Transcript.model_validate_json(transcript)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail="transcript is not a valid Parakeet transcript") from e
    try:
        extension = audio.check_format(file.filename, file.content_type)
        data = audio.read_upload(file, settings.max_upload_bytes)
        waveform = audio.decode(data, extension, settings.max_audio_seconds)
    except audio.AudioError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    try:
        used = given if given is not None else parakeet_service.transcribe(waveform)
        return fluency_service.analyze(waveform, used, part)
    except Exception as e:
        logger.exception("fluency analysis failed")
        raise HTTPException(status_code=500, detail="the analysis failed") from e
