from __future__ import annotations

import io
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image

from ..deps import PredictorRegistry, get_registry
from ..schemas import CompareCell, CompareMatrixResponse, ImagePredictionResponse

router = APIRouter(tags=["predict"])


@router.post("/predict/image", response_model=ImagePredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    bundle: str = Form(...),
    task: int = Form(10),
    variant: str = Form("proposed"),
    topk: int = Form(5),
    reg: PredictorRegistry = Depends(get_registry),
) -> ImagePredictionResponse:
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        predictor = reg.get(bundle, task, variant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi đọc ảnh hoặc nạp bundle: {exc}") from exc

    res = predictor.predict_one(img, topk=topk)
    return ImagePredictionResponse(
        bundle=bundle,
        task=task,
        variant=variant,
        runtime=res["runtime"],
        top1=res["top1"],
        topk=res["topk"],
        is_unknown=res["is_unknown"],
        threshold=res["threshold"],
        latency_ms=res["latency_ms"],
    )


@router.post("/predict/compare", response_model=CompareMatrixResponse)
async def predict_compare_across_tasks(
    file: UploadFile = File(...),
    bundle: str = Form(...),
    true_class_id: int | None = Form(None),
    reg: PredictorRegistry = Depends(get_registry),
) -> CompareMatrixResponse:
    """Trang Forgetting Comparison: Cho 1 ảnh thuộc lớp cũ, chạy dự đoán qua mọi Task x mọi Variant."""
    t0 = time.perf_counter()
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    bundles_meta = {b["name"]: b for b in reg.list_bundles()}
    if bundle not in bundles_meta:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy bundle '{bundle}'")

    bmeta = bundles_meta[bundle]
    tasks = bmeta["available_tasks"]
    variants = bmeta["variants"]
    cells: list[CompareCell] = []

    for t in tasks:
        # Trích xuất đặc trưng z một lần cho mỗi Task t, sau đó dùng chung cho các variant của Task đó!
        base_pred = reg.get(bundle, t, variants[0])
        z_vec = base_pred.extract_z([img])
        for v in variants:
            vp = reg.get(bundle, t, v)
            d_row = vp.distances_from_z(z_vec)[0]
            top1 = vp.format_distances_row(d_row, topk=1)["top1"]
            is_correct = (int(top1["class_id"]) == int(true_class_id)) if true_class_id is not None else None
            cells.append(CompareCell(task=t, variant=v, top1=top1, correct=is_correct))

    dt = (time.perf_counter() - t0) * 1000.0
    return CompareMatrixResponse(
        bundle=bundle,
        true_class_id=true_class_id,
        tasks=tasks,
        variants=variants,
        cells=cells,
        latency_ms=round(dt, 2),
    )

