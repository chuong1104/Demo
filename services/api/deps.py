from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

from .settings import ROOT_DIR, settings

if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from efcil.bundle.runtime import BaseRuntime, Predictor, build_runtime  # noqa: E402


class PredictorRegistry:
    """Quản lý & cache các Predictor theo (bundle, task, variant).
    Các variant trong cùng (bundle, task) dùng chung 1 Runtime (ONNX/Torch) để tiết kiệm RAM/VRAM.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runtimes: dict[tuple[str, int], BaseRuntime] = {}
        self._predictors: dict[tuple[str, int, str], Predictor] = {}

    def ensure_demo_bundle_if_empty(self) -> None:
        broot = settings.bundle_root
        broot.mkdir(parents=True, exist_ok=True)
        existing = [d for d in broot.iterdir() if d.is_dir() and list(d.glob("task_*/manifest.json"))]
        if not existing:
            gen_script = ROOT_DIR / "scripts" / "generate_demo_bundle.py"
            if gen_script.exists():
                import subprocess

                print("[API] Chưa có bundle nào -> tự động khởi tạo cub200_demo...")
                subprocess.run([sys.executable, str(gen_script)], check=False)

    def list_bundles(self) -> list[dict[str, Any]]:
        self.ensure_demo_bundle_if_empty()
        out: list[dict[str, Any]] = []
        if not settings.bundle_root.exists():
            return out
        for bdir in sorted(settings.bundle_root.iterdir()):
            if not bdir.is_dir():
                continue
            task_dirs = sorted(bdir.glob("task_*"))
            avail_tasks: list[int] = []
            latest_manifest: dict[str, Any] = {}
            for td in task_dirs:
                mf = td / "manifest.json"
                if mf.exists():
                    with open(mf, "r", encoding="utf-8") as f:
                        latest_manifest = json.load(f)
                    avail_tasks.append(int(latest_manifest["task"]))
            if avail_tasks:
                out.append(
                    {
                        "name": bdir.name,
                        "dataset": latest_manifest.get("dataset", "unknown"),
                        "num_tasks": int(latest_manifest.get("num_tasks", len(avail_tasks))),
                        "available_tasks": sorted(avail_tasks),
                        "variants": list(latest_manifest.get("variants", ["proposed"])),
                        "is_simulated": bool(latest_manifest.get("is_simulated", False)),
                        "has_onnx": bool(latest_manifest.get("has_onnx", False)),
                        "has_pt": bool(latest_manifest.get("has_pt", False)),
                        "git_commit": str(latest_manifest.get("git_commit", "unknown")),
                    }
                )
        return out

    def resolve_task_dir(self, bundle: str, task: int) -> Path:
        tdir = settings.bundle_root / bundle / f"task_{int(task):02d}"
        if not (tdir / "manifest.json").exists():
            raise FileNotFoundError(f"Không tìm thấy bundle '{bundle}' ở task_{int(task):02d}")
        return tdir

    def get(self, bundle: str, task: int, variant: str = "proposed") -> Predictor:
        key = (bundle, int(task), variant)
        with self._lock:
            if key in self._predictors:
                return self._predictors[key]
            tdir = self.resolve_task_dir(bundle, task)
            rt_key = (bundle, int(task))
            if rt_key not in self._runtimes:
                self._runtimes[rt_key] = build_runtime(
                    tdir, preferred=settings.runtime, device=settings.device
                )
            pred = Predictor(tdir, runtime=self._runtimes[rt_key], variant=variant, device=settings.device)
            self._predictors[key] = pred
            return pred

    def clear_cache(self) -> None:
        with self._lock:
            self._predictors.clear()
            self._runtimes.clear()


registry = PredictorRegistry()


def get_registry() -> PredictorRegistry:
    return registry

