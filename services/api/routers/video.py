from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..deps import PredictorRegistry, get_registry
from ..schemas import VideoJobResponse
from ..workers.video_jobs import job_store, process_video_file

router = APIRouter(tags=["video"])


@router.post("/video/jobs", response_model=VideoJobResponse)
async def submit_video_job(
    file: UploadFile = File(...),
    bundle: str = Form(...),
    task: int = Form(10),
    variant: str = Form("proposed"),
    fps_sample: float = Form(1.0),
    reg: PredictorRegistry = Depends(get_registry),
) -> VideoJobResponse:
    try:
        predictor = reg.get(bundle, task, variant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    jid = job_store.create()
    worker = threading.Thread(
        target=process_video_file,
        args=(jid, tmp_path, predictor, fps_sample),
        daemon=True,
    )
    worker.start()
    return VideoJobResponse(**job_store.get(jid))


@router.post("/video/demo-clip", response_model=VideoJobResponse)
def run_synthetic_demo_clip(
    bundle: str = Form("cub200_demo"),
    task: int = Form(10),
    variant: str = Form("proposed"),
    target_class_id: int = Form(0),
    reg: PredictorRegistry = Depends(get_registry),
) -> VideoJobResponse:
    """Tạo nhanh một chuỗi 12 frame giả lập (12 giây) của một loài chim để kiểm thử timeline video ngay lập tức."""
    predictor = reg.get(bundle, task, variant)
    jid = job_store.create()
    rng = np.random.default_rng(target_class_id + 99)

    if target_class_id in predictor.class_ids:
        col = predictor.class_ids.index(target_class_id)
        center = predictor.mu_hat[col]
    else:
        center = predictor.mu_hat[0]

    frames_out = []
    D_rows = []
    for fi in range(12):
        # Đôi lúc frame bị rung/nhòe nhẹ ở giây thứ 5
        noise_scale = 0.28 if fi == 5 else 0.08
        z_sim = center + rng.standard_normal(center.shape).astype(np.float32) * noise_scale
        d_row = predictor.distances_from_z(z_sim[None, :])[0]
        D_rows.append(d_row)
        fmt = predictor.format_distances_row(d_row, topk=5)
        frames_out.append(
            {
                "frame_index": fi,
                "timestamp_sec": float(fi),
                "top1": fmt["top1"],
                "topk": fmt["topk"],
            }
        )

    med = np.median(np.stack(D_rows, axis=0), axis=0)
    agg = predictor.format_distances_row(med, topk=1)["top1"]
    job_store.update(
        jid,
        status="done",
        progress=1.0,
        fps_video=25.0,
        sampled_frames=12,
        aggregated_top1=agg,
        frames=frames_out,
    )
    return VideoJobResponse(**job_store.get(jid))


@router.get("/video/jobs/{job_id}", response_model=VideoJobResponse)
def get_video_job_status(job_id: str) -> VideoJobResponse:
    j = job_store.get(job_id)
    if j is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job {job_id}")
    return VideoJobResponse(**j)

