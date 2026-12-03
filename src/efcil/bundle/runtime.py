from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from ..classifier.mahalanobis import mahalanobis_distances
from ..data.transforms import Preprocessor


class BaseRuntime:
    name: str = "base"

    def features(self, batch_chw: np.ndarray) -> np.ndarray:
        """Nhận batch [B, 3, H, W] float32 đã normalize -> trả về z [B, S] float32."""
        raise NotImplementedError


class OnnxRuntime(BaseRuntime):
    name = "onnx"

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = [p for p in providers if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), providers=avail or ["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        out_names = [o.name for o in self.sess.get_outputs()]
        self.z_name = "z" if "z" in out_names else out_names[-1]

    def features(self, batch_chw: np.ndarray) -> np.ndarray:
        out = self.sess.run([self.z_name], {self.input_name: batch_chw.astype(np.float32)})[0]
        return np.asarray(out, dtype=np.float32)


class TorchRuntime(BaseRuntime):
    name = "torch"

    def __init__(self, pt_path: Path, device: str = "cpu"):
        import torch

        from ..models.efcil_net import build_efcil_net

        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        self.device = device
        self.model = build_efcil_net(
            feat_dim=int(ckpt.get("feat_dim", 512)),
            proj_dim=int(ckpt.get("proj_dim", 64)),
            pretrained=False,
            cifar_stem=bool(ckpt.get("cifar_stem", False)),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)

    def features(self, batch_chw: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(batch_chw.astype(np.float32)).to(self.device)
            _, z = self.model(x)
            return z.float().cpu().numpy()


class MockProjectionRuntime(BaseRuntime):
    """Runtime nhẹ dùng ma trận chiếu cố định (dùng cho demo giả lập trước khi train trên Colab)."""

    name = "mock"

    def __init__(self, mock_npz: Path | None = None, proj_dim: int = 64):
        if mock_npz is not None and mock_npz.exists():
            d = np.load(mock_npz)
            self.W = d["W"].astype(np.float32)  # [D_pool, S]
            self.b = d["b"].astype(np.float32)  # [S]
        else:
            rng = np.random.default_rng(1993)
            self.W = (rng.standard_normal((192, proj_dim)) / np.sqrt(192)).astype(np.float32)
            self.b = np.zeros((proj_dim,), dtype=np.float32)

    @staticmethod
    def pool_descriptor(batch_chw: np.ndarray) -> np.ndarray:
        # Chia lưới 8x8 trên 3 kênh RGB -> 3 * 8 * 8 = 192 đặc trưng màu-không gian bất biến kích thước
        B, C, H, W = batch_chw.shape
        gh, gw = 8, 8
        sh, sw = max(1, H // gh), max(1, W // gw)
        cropped = batch_chw[:, :, : sh * gh, : sw * gw]
        grid = cropped.reshape(B, C, gh, sh, gw, sw).mean(axis=(3, 5))
        return grid.reshape(B, -1).astype(np.float32)

    def features(self, batch_chw: np.ndarray) -> np.ndarray:
        desc = self.pool_descriptor(batch_chw)
        return desc @ self.W + self.b


def build_runtime(bundle_dir: Path, preferred: str = "auto", device: str = "cpu") -> BaseRuntime:
    onnx_p = bundle_dir / "model.onnx"
    pt_p = bundle_dir / "model.pt"
    mock_p = bundle_dir / "mock_proj.npz"

    order = [preferred] if preferred != "auto" else ["onnx", "torch", "mock"]
    for mode in order:
        if mode == "onnx" and onnx_p.exists():
            try:
                return OnnxRuntime(onnx_p)
            except Exception:
                continue
        if mode == "torch" and pt_p.exists():
            try:
                return TorchRuntime(pt_p, device=device)
            except Exception:
                continue
        if mode == "mock":
            return MockProjectionRuntime(mock_p)
    return MockProjectionRuntime(mock_p)


@dataclass
class PredictionItem:
    class_id: int
    name: str
    learned_at_task: int
    distance: float


class Predictor:
    """Lớp suy luận thống nhất cho FastAPI, xử lý Video và Camera AI ở biên."""

    def __init__(
        self,
        bundle_dir: str | Path,
        runtime: BaseRuntime | str = "auto",
        variant: str = "proposed",
        device: str = "cpu",
    ):
        self.bundle_dir = Path(bundle_dir)
        self.variant = variant
        self.preprocessor = Preprocessor.from_json(self.bundle_dir / "preprocess.json")
        if isinstance(runtime, BaseRuntime):
            self.runtime = runtime
        else:
            self.runtime = build_runtime(self.bundle_dir, preferred=runtime, device=device)

        with open(self.bundle_dir / "classes.json", "r", encoding="utf-8") as f:
            cls_list = json.load(f)
        self.class_map: dict[int, dict[str, Any]] = {int(c["class_id"]): c for c in cls_list}

        cal_path = self.bundle_dir / "calibration.json"
        if cal_path.exists():
            with open(cal_path, "r", encoding="utf-8") as f:
                cal = json.load(f)
            self.open_set_threshold = float(cal.get("open_set_threshold", 2.0))
        else:
            self.open_set_threshold = 2.0

        self.load_variant_stats(variant)

    def load_variant_stats(self, variant: str) -> None:
        fname = "stats.npz" if variant == "proposed" else f"stats_{variant}.npz"
        spath = self.bundle_dir / fname
        if not spath.exists():
            spath = self.bundle_dir / "stats.npz"
        d = np.load(spath)
        self.mu_hat = d["mu_hat"].astype(np.float32)
        self.R_inv = d["R_inv"].astype(np.float32)
        self.class_ids = [int(x) for x in d["class_ids"].tolist()]
        self.variant = variant

    def extract_z(self, images: Iterable[Image.Image | np.ndarray]) -> np.ndarray:
        batch = self.preprocessor(images)
        return self.runtime.features(batch)

    def distances_from_z(self, z: np.ndarray) -> np.ndarray:
        return mahalanobis_distances(z, self.mu_hat, self.R_inv)

    def distances(self, images: Iterable[Image.Image | np.ndarray]) -> np.ndarray:
        return self.distances_from_z(self.extract_z(images))

    def format_distances_row(
        self, dist_row: np.ndarray, topk: int = 5, latency_ms: float = 0.0
    ) -> dict[str, Any]:
        k = min(int(topk), len(dist_row))
        order = np.argsort(dist_row)[:k]
        items: list[dict[str, Any]] = []
        for col in order:
            cid = self.class_ids[int(col)]
            meta = self.class_map.get(cid, {"name": f"Class_{cid:03d}", "learned_at_task": 1})
            items.append(
                {
                    "class_id": cid,
                    "name": meta["name"],
                    "learned_at_task": int(meta["learned_at_task"]),
                    "distance": round(float(dist_row[int(col)]), 4),
                }
            )
        is_unknown = items[0]["distance"] > self.open_set_threshold if items else True
        return {
            "top1": items[0],
            "topk": items,
            "is_unknown": bool(is_unknown),
            "threshold": round(self.open_set_threshold, 4),
            "runtime": self.runtime.name,
            "latency_ms": round(float(latency_ms), 2),
        }

    def predict_one(self, image: Image.Image | np.ndarray, topk: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        d = self.distances([image])[0]
        dt = (time.perf_counter() - t0) * 1000.0
        return self.format_distances_row(d, topk=topk, latency_ms=dt)

