"""GET /api/health: liveness, and which models are loaded."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    models = {name: is_ready() for name, is_ready in request.app.state.model_status.items()}
    return {"status": "ok", "models": models}
