from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import PredictorRegistry, get_registry
from ..schemas import HealthResponse
from ..settings import settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(reg: PredictorRegistry = Depends(get_registry)) -> HealthResponse:
    bundles = [b["name"] for b in reg.list_bundles()]
    return HealthResponse(
        status="ok",
        default_runtime=settings.runtime,
        device=settings.device,
        bundle_root=str(settings.bundle_root),
        run_root=str(settings.run_root),
        available_bundles=bundles,
    )

