from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from ..settings import ROOT_DIR, settings
from efcil.eval.viz_export import block_downsample_matrix  # noqa: E402

router = APIRouter(tags=["research"])


def _run_dir(bundle: str) -> Path:
    d = settings.run_root / bundle
    if not d.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dữ liệu nghiên cứu cho run '{bundle}'")
    return d


@router.get("/research/{bundle}/metrics")
def get_run_metrics(bundle: str) -> dict[str, Any]:
    summary_file = _run_dir(bundle) / "metrics_summary.json"
    if not summary_file.exists():
        raise HTTPException(status_code=404, detail="Chưa có metrics_summary.json cho run này")
    with open(summary_file, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/research/{bundle}/stage2")
def get_stage2_log(bundle: str, task: int = Query(2, ge=2)) -> dict[str, Any]:
    log_path = _run_dir(bundle) / f"task_{task:02d}" / "viz" / "stage2_log.json"
    if not log_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Không có stage2_log.json ở Task {task} (Task 1 không chạy Stage II).",
        )
    with open(log_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/research/{bundle}/adv-image/{task}/{filename}")
def get_adversarial_thumbnail(bundle: str, task: int, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    img_p = _run_dir(bundle) / f"task_{task:02d}" / "viz" / "adv_samples" / safe_name
    if not img_p.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh minh họa")
    return FileResponse(img_p)


@router.get("/research/{bundle}/transport")
def get_transport_matrix(
    bundle: str,
    task: int = Query(2, ge=2),
    space: str = Query("z", pattern="^(z|h)$"),
    subtract_identity: bool = Query(True),
    r0: int = Query(0, ge=0),
    c0: int = Query(0, ge=0),
    size: int = Query(0, ge=0),
) -> dict[str, Any]:
    npz_p = _run_dir(bundle) / f"task_{task:02d}" / "viz" / "transport.npz"
    if not npz_p.exists():
        raise HTTPException(status_code=404, detail=f"Không có transport.npz cho Task {task}")
    data = np.load(npz_p)
    mat = data["phi_z" if space == "z" else "phi_h"].astype(np.float64)
    orig_shape = list(mat.shape)

    if subtract_identity:
        mat = mat - np.eye(mat.shape[0], dtype=np.float64)

    frob_diff = float(
        np.linalg.norm(
            data["phi_z" if space == "z" else "phi_h"].astype(np.float64)
            - np.eye(orig_shape[0], dtype=np.float64),
            ord="fro",
        )
    )

    if size > 0:
        view = mat[r0 : r0 + size, c0 : c0 + size]
        downsampled = False
    elif mat.shape[0] > 128:
        view = block_downsample_matrix(mat, target_size=128)
        downsampled = True
    else:
        view = mat
        downsampled = False

    return {
        "bundle": bundle,
        "task": task,
        "space": space,
        "original_shape": orig_shape,
        "returned_shape": list(view.shape),
        "downsampled": downsampled,
        "subtract_identity": subtract_identity,
        "frob_minus_identity": round(frob_diff, 4),
        "matrix": np.round(view, 5).tolist(),
    }


@router.get("/research/{bundle}/pca")
def get_pca_projection(bundle: str, task: int = Query(2, ge=1)) -> dict[str, Any]:
    pca_p = _run_dir(bundle) / f"task_{task:02d}" / "viz" / "pca_points.npz"
    if not pca_p.exists():
        raise HTTPException(status_code=404, detail=f"Không có pca_points.npz cho Task {task}")
    d = np.load(pca_p)

    def _parse_dict(key: str) -> dict[str, Any]:
        if key not in d:
            return {}
        raw = str(d[key][0])
        return ast.literal_eval(raw) if raw else {}

    # Đọc tên lớp từ bundle nếu có
    cls_names: dict[int, str] = {}
    cls_json = settings.bundle_root / bundle / f"task_{task:02d}" / "classes.json"
    if cls_json.exists():
        with open(cls_json, "r", encoding="utf-8") as f:
            for item in json.load(f):
                cls_names[int(item["class_id"])] = item["name"]

    selected = [int(x) for x in d["selected_classes"].tolist()]
    return {
        "bundle": bundle,
        "task": task,
        "selected_classes": [
            {"class_id": c, "name": cls_names.get(c, f"Class_{c:03d}")} for c in selected
        ],
        "points": np.round(d["points"], 4).tolist(),
        "labels": [int(x) for x in d["labels"].tolist()],
        "before_means": _parse_dict("before_mean_json"),
        "before_covs": _parse_dict("before_cov_json"),
        "after_means": _parse_dict("after_mean_json"),
        "after_covs": _parse_dict("after_cov_json"),
        "empirical_means": _parse_dict("empirical_mean_json"),
        "empirical_covs": _parse_dict("empirical_cov_json"),
    }


@router.get("/demo-samples")
def list_demo_sample_images() -> list[dict[str, Any]]:
    samples_json = ROOT_DIR / "web" / "public" / "demo-assets" / "samples.json"
    if not samples_json.exists():
        return []
    with open(samples_json, "r", encoding="utf-8") as f:
        return json.load(f)

