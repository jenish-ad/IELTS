"""FastAPI application: CORS, the routers of every assessment module, models preloaded at startup.

Run from ``server/``: ``uv run server.py --reload``.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.routes import band, fluency, health, language, parakeet, phonemes
from app.services import band as band_service
from app.services import fluency as fluency_service
from app.services import language as language_service
from app.services import parakeet as parakeet_service
from app.services import phonemes as phoneme_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

# One entry per ML module: how to load its models and whether they are loaded.
MODULES = {
    "phonemes": phoneme_service,
    "parakeet": parakeet_service,
    "language": language_service,
    "fluency": fluency_service,
    "band": band_service,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.preload_models:
        for name, service in MODULES.items():
            logger.info("loading the %s models on device %s", name, settings.device)
            await run_in_threadpool(service.load, settings.device)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="IELTS Speaking API", version="0.1.0", lifespan=lifespan)
    app.state.model_status = {name: service.is_ready for name, service in MODULES.items()}
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(phonemes.router)
    app.include_router(parakeet.router)
    app.include_router(language.router)
    app.include_router(fluency.router)
    app.include_router(band.router)
    return app


app = create_app()
