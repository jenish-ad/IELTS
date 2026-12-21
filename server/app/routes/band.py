"""POST /api/band/predict: the overall IELTS Speaking band of a test, from the results of its answers."""

import logging

from fastapi import APIRouter, HTTPException

from app.schemas.band import BandRequest, BandResult
from app.services import band as band_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/band", tags=["band"])


@router.post("/predict", response_model=BandResult)
def predict(body: BandRequest) -> BandResult:
    """Predict the band from every answer's pronunciation, fluency and language results (any may be missing:
    the band is then predicted without it, and flagged unreliable)."""
    try:
        return band_service.predict(body.answers)
    except band_service.NotTrainedError as e:
        raise HTTPException(status_code=503, detail="the band model is not trained") from e
    except Exception as e:
        logger.exception("band prediction failed")
        raise HTTPException(status_code=500, detail="the prediction failed") from e
