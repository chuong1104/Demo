from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..classifier.mahalanobis import precompute_mahalanobis_params
from ..data.task_split import TaskSplit
from ..data.transforms import PreprocessSpec
from ..stats.gaussian import ClassStats
from ..utils import atomic_write_json, get_git_commit


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx_model(model, out_path: Path, crop_size: int) -> bool:
    """Xuất EFCILNet sang ONNX với dynamic batch cho FastAPI CPU, HF Spaces và Camera Edge."""
    try:
        import torch

        model_cpu = model.eval().cpu()
        dummy = torch.randn(1, 3, crop_size, crop_size, dtype=torch.float32)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(out_path),
                input_names=["image"],
                output_names=["h", "z"],
                dynamic_axes={"image": {0: "B"}, "h": {0: "B"}, "z": {0: "B"}},
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(out_path),
                input_names=["image"],
                output_names=["h", "z"],
                dynamic_axes={"image": {0: "B"}, "h": {0: "B"}, "z": {0: "B"}},
                opset_version=17,
            )
        return True
    except Exception as exc:
        print(f"[Warn] Không xuất được ONNX ({exc}); bundle vẫn lưu model.pt.")
        return False


def export_task_bundle(
    bundle_dir: str | Path,
    task_idx_1based: int,
    split: TaskSplit,
    spec: PreprocessSpec,
    stats_by_variant: dict[str, ClassStats],
    gamma: float = 0.1,
    open_set_threshold: float = 1.8,
    model=None,
    export_onnx: bool = True,
    extra_manifest: dict[str, Any] | None = None,
) -> Path:
    """Đóng gói Model Bundle độc lập cho Task t (dùng chung cho API, Web và Camera AI)."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)

    spec.to_json(bdir / "preprocess.json")

    seen_ids = stats_by_variant["proposed"].class_ids
    classes_meta = [
        {
            "class_id": int(cid),
            "name": split.class_names.get(str(cid), f"Class_{cid:03d}"),
            "learned_at_task": split.task_of_class(int(cid)),
        }
        for cid in seen_ids
    ]
    atomic_write_json(bdir / "classes.json", classes_meta)
    atomic_write_json(
        bdir / "calibration.json",
        {"gamma": float(gamma), "open_set_threshold": float(open_set_threshold)},
    )

    # Lưu sẵn mu_hat và R_inv cho từng variant để thiết bị biên không phải tính nghịch đảo ma trận
    for var_name, st in stats_by_variant.items():
        mu_hat, R_inv = precompute_mahalanobis_params(st.mu, st.Sigma, gamma=gamma)
        fname = "stats.npz" if var_name == "proposed" else f"stats_{var_name}.npz"
        np.savez_compressed(
            bdir / fname,
            mu_hat=mu_hat,
            R_inv=R_inv,
            m=st.m.astype(np.float32),
            mu=st.mu.astype(np.float32),
            Sigma=st.Sigma.astype(np.float32),
            class_ids=np.asarray(st.class_ids, dtype=np.int64),
        )

    has_pt, has_onnx = False, False
    if model is not None:
        import torch

        torch.save(
            {
                "state_dict": model.state_dict(),
                "feat_dim": model.feat_dim,
                "proj_dim": model.proj_dim,
                "cifar_stem": spec.crop_size <= 64,
            },
            bdir / "model.pt",
        )
        has_pt = True
        if export_onnx:
            has_onnx = export_onnx_model(model, bdir / "model.onnx", spec.crop_size)

    checksums = {
        p.name: _sha256_file(p)
        for p in sorted(bdir.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "version": "1.0",
        "dataset": split.dataset,
        "task": int(task_idx_1based),
        "num_tasks": split.num_tasks,
        "num_seen_classes": len(seen_ids),
        "variants": list(stats_by_variant.keys()),
        "has_onnx": has_onnx,
        "has_pt": has_pt,
        "git_commit": get_git_commit(),
        "files_sha256": checksums,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    atomic_write_json(bdir / "manifest.json", manifest)
    return bdir

