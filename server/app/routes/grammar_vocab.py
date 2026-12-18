"""POST /api/grammar-vocab/analyze: grammar and vocabulary scoring with an optional band prediction."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.config import Settings, get_settings
from app.schemas.grammar_vocab import GrammarVocabularyAnalysis, GrammarVocabularyRequest
from app.services import grammar_vocab as grammar_vocab_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/grammar-vocab", tags=["grammar and vocabulary"])


@router.post("/analyze", response_model=GrammarVocabularyAnalysis)
def analyze(
    request: GrammarVocabularyRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> GrammarVocabularyAnalysis:
    """Evaluate the recognized or corrected transcript, without sending audio to Gemini."""
    try:
        return grammar_vocab_service.analyze(
            request.transcript,
            request.pronunciation_error_rate,
            settings.gemini_api_key,
            settings.gemini_model,
        )
    except grammar_vocab_service.grammar_vocab.GeminiConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except grammar_vocab_service.grammar_vocab.GeminiProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception as error:
        logger.exception("grammar and vocabulary analysis failed")
        raise HTTPException(status_code=500, detail="the analysis failed") from error
