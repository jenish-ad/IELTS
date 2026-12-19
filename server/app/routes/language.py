"""POST /api/language/analyze: vocabulary and grammar scores (0-10) of a transcript."""

import logging

from fastapi import APIRouter, HTTPException

from app.schemas.language import LanguageRequest, LanguageResult
from app.services import language as language_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/language", tags=["language"])


@router.post("/analyze", response_model=LanguageResult)
def analyze(body: LanguageRequest) -> LanguageResult:
    """Grade ``body.transcript`` with Gemini.

    Declared without ``async`` on purpose: the Gemini call blocks, so FastAPI runs it in a worker thread.
    """
    if not body.transcript.strip():
        raise HTTPException(status_code=422, detail="the transcript is empty")
    try:
        return language_service.analyze(body.transcript, body.question)
    except language_service.NotConfiguredError as e:
        raise HTTPException(status_code=503, detail="grading is not configured: set GEMINI_API_KEY in .env") from e
    except Exception as e:
        logger.exception("language grading failed")
        raise HTTPException(status_code=502, detail="the grading service failed") from e
