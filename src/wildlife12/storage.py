import hashlib
import json
import shutil
from pathlib import Path

import torch


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_checkpoint(path, state):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    torch.load(temp, map_location="cpu", weights_only=False)
    temp.replace(path)


def sync_run(output, destination, verbose=True):
    if not destination:
        return
    output, destination = Path(output), Path(destination)
    if output.resolve() == destination.resolve():
        raise ValueError("persist_dir cần khác output_dir")
    destination.mkdir(parents=True, exist_ok=True)
    # Dấu hoàn tất được copy sau cùng.
    files = sorted(output.iterdir(), key=lambda p: p.name == "COMPLETE.json")
    marker = destination / "COMPLETE.json"
    if marker.exists():
        marker.unlink()
    for source in files:
        if source.is_file():
            temp = destination / (source.name + ".tmp")
            shutil.copy2(source, temp)
            if sha256(source) != sha256(temp):
                raise IOError(f"Drive copy lỗi: {source.name}")
            temp.replace(destination / source.name)
    if verbose:
        print(f"Đã kiểm tra và lưu: {destination}", flush=True)
