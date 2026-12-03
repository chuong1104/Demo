from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.bundle.export import export_onnx_model  # noqa: E402
from efcil.bundle.runtime import OnnxRuntime, TorchRuntime  # noqa: E402
from efcil.data.transforms import PreprocessSpec  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất model.pt trong bundle sang ONNX và kiểm tra sai số")
    parser.add_argument("--bundle-dir", type=str, required=True)
    args = parser.parse_args()

    bdir = Path(args.bundle_dir)
    spec = PreprocessSpec.from_json(bdir / "preprocess.json")
    torch_rt = TorchRuntime(bdir / "model.pt", device="cpu")
    onnx_path = bdir / "model.onnx"

    ok = export_onnx_model(torch_rt.model, onnx_path, crop_size=spec.crop_size)
    if not ok:
        raise SystemExit(1)

    onnx_rt = OnnxRuntime(onnx_path)
    rng = np.random.default_rng(0)
    dummy = rng.standard_normal((8, 3, spec.crop_size, spec.crop_size)).astype(np.float32)
    z_pt = torch_rt.features(dummy)
    z_ox = onnx_rt.features(dummy)
    max_diff = float(np.max(np.abs(z_pt - z_ox)))
    print(f"[OK] Xuất ONNX thành công: {onnx_path} | Sai số tuyệt đối lớn nhất |z_pt - z_onnx| = {max_diff:.6f}")
    if max_diff > 1e-3:
        raise RuntimeError(f"Sai số ONNX vượt ngưỡng 1e-3: {max_diff}")


if __name__ == "__main__":
    main()

