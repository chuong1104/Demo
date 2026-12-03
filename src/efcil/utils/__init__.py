from __future__ import annotations

import json
import os
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resolve_precision(precision: str = "auto") -> str:
    try:
        import torch

        if not torch.cuda.is_available():
            return "fp32"
        if precision == "auto":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        return precision
    except ImportError:
        return "fp32"


def configure_cuda_hardware(tf32: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": False, "device_name": "cpu"}
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
            torch.backends.cudnn.allow_tf32 = bool(tf32)
    except ImportError:
        pass
    return info


def autocast_ctx(precision: str):
    if precision in ("fp16", "bf16"):
        import torch

        if torch.cuda.is_available():
            dtype = torch.float16 if precision == "fp16" else torch.bfloat16
            return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def atomic_write_json(path: str | Path, data: Any) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, dst)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    import torch

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)

