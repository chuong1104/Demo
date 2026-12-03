from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import PredictorRegistry, get_registry
from ..schemas import BundleInfo

router = APIRouter(tags=["bundles"])


@router.get("/bundles", response_model=list[BundleInfo])
def list_bundles(reg: PredictorRegistry = Depends(get_registry)) -> list[dict[str, Any]]:
    return reg.list_bundles()


@router.get("/bundles/{bundle}/classes")
def get_bundle_classes(
    bundle: str,
    task: int = Query(10, ge=1),
    reg: PredictorRegistry = Depends(get_registry),
) -> list[dict[str, Any]]:
    try:
        tdir = reg.resolve_task_dir(bundle, task)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with open(tdir / "classes.json", "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/bundles/reload")
def reload_bundles(reg: PredictorRegistry = Depends(get_registry)) -> dict[str, Any]:
    """Xóa cache Predictor để nhận ngay bundle mới đồng bộ từ Google Drive / Colab."""
    reg.clear_cache()
    return {"reloaded": True, "bundles": reg.list_bundles()}

