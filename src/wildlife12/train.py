import json
import platform
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from wildlife12.data import CLASSES, MEAN, STD, TaskDataset, read_manifest, stage_images, summary, task_rows
from wildlife12.gaussian import GaussianClassifier, compute_stats
from wildlife12.model import Representation, anti_collapse
from wildlife12.storage import save_checkpoint, sha256, sync_run, write_json


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(rows, root, split, config, train=False, generator=None):
    return DataLoader(
        TaskDataset(rows, root, split, train), batch_size=config["batch_size"],
        shuffle=train, num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
        # AC cần batch >= 2; stats/validation/test luôn đọc đủ.
        drop_last=train, worker_init_fn=seed_worker, generator=generator,
    )


class AccessLog:
    """Ghi từ batch đã nhận ở tiến trình chính, không mất log do worker."""
    def __init__(self, state=None):
        self.state = state or {}

    def __call__(self, role, labels, ids):
        for cid, sample_id in zip(labels.tolist(), ids):
            key = f"{role}/{CLASSES[cid]}"
            counts = self.state.setdefault(key, {})
            counts[sample_id] = counts.get(sample_id, 0) + 1

    def report(self):
        return {key: {"unique_images": len(counts), "reads": sum(counts.values())}
                for key, counts in self.state.items()}


@torch.no_grad()
def validate(model, head, loader, device, access):
    model.eval()
    head.eval()
    total, correct, loss = 0, 0, 0.0
    for images, labels, ids in loader:
        access("validation", labels, ids)
        images, labels = images.to(device), labels.to(device)
        _, z = model(images)
        logits = head(z)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += int((logits.argmax(1) == labels).sum())
        total += len(labels)
    return {"ce": loss / total, "accuracy": correct / total}


def train_task0(config, resume=None, smoke=False):
    config = dict(config)
    if smoke:
        config["epochs"] = 1
        config["method"] = "ce_smoke"
        config["lambda_ac"] = 0.0
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "COMPLETE.json").exists():
        raise ValueError("Run đã hoàn tất; dùng output_dir mới")
    if not resume and any(output.iterdir()):
        raise ValueError("Thư mục run không rỗng; chọn run mới hoặc --resume")
    for key in ["epochs", "batch_size", "lr", "gamma", "covariance_jitter", "ac_jitter", "ac_beta"]:
        if config[key] <= 0:
            raise ValueError(f"{key} phải dương")
    if config["batch_size"] < 2 or config["num_workers"] < 0 or config["lambda_ac"] < 0:
        raise ValueError("Batch >= 2, workers và lambda_ac >= 0")
    manifest = Path(config["data_root"]) / config["manifest"]
    rows = read_manifest(manifest)
    train_rows = task_rows(rows, "train", smoke)
    val_rows = task_rows(rows, "validation", smoke)
    split_hash = sha256(manifest)
    print(json.dumps(summary(train_rows + val_rows), indent=2), flush=True)
    stage_images(train_rows + val_rows, config["data_root"], config["stage_dir"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = make_loader(train_rows, config["stage_dir"], "train", config, True, generator)
    val_loader = make_loader(val_rows, config["stage_dir"], "validation", config)
    if len(train_loader) == 0:
        raise ValueError("Số ảnh train nhỏ hơn batch_size; giảm batch")
    model, head = Representation().to(device), nn.Linear(64, 3).to(device)
    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.SGD(params, lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    use_amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    access, start = AccessLog(), 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["config"] != config or state["split_hash"] != split_hash:
            raise ValueError("Resume khác config hoặc split. Giữ nguyên config của run cũ")
        model.load_state_dict(state["model_state"])
        head.load_state_dict(state["head_state"])
        optimizer.load_state_dict(state["optimizer"])
        # Optimizer được nạp từ CPU; chuyển momentum buffers sang GPU.
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    values[key] = value.to(device)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start = state["epoch"] + 1
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        generator.set_state(state["loader_rng"])
        access = AccessLog(state["access"])
        # Loại dòng log của epoch chưa có trong resume nếu ngắt giữa hai lần ghi.
        log_path = output / "train_log.jsonl"
        log_path.write_text("".join(json.dumps(r) + "\n" for r in state["history"]), encoding="utf-8")
    history = state["history"] if resume else []
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                   "commit": commit, "deterministic_algorithms": False}
    write_json(output / "resolved_config.json", config)
    write_json(output / "environment.json", environment)
    write_json(output / "dataset_snapshot.json", {"split_hash": split_hash, "classes": CLASSES,
               "actual": summary(train_rows + val_rows),
               "targets_per_class": {"train": 1040, "validation": 130, "test": 130}})
    for epoch in range(start, config["epochs"]):
        begin = time.time()
        model.train()
        head.train()
        totals = Counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for images, labels, ids in train_loader:
            access("train", labels, ids)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                _, z = model(images)
                logits = head(z)
                ce = F.cross_entropy(logits, labels)
            # Covariance và Cholesky luôn ở FP32, ngoài autocast.
            ac = anti_collapse(z, config["ac_beta"], config["ac_jitter"]) if config["lambda_ac"] else z.new_zeros(())
            loss = ce + config["lambda_ac"] * ac
            if not torch.isfinite(loss):
                raise ValueError("Loss NaN/Inf; kiểm tra dữ liệu, LR và AC")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            n = len(labels)
            totals.update({"n": n, "ce": ce.item() * n, "ac": ac.item() * n,
                           "correct": int((logits.argmax(1) == labels).sum())})
        val = validate(model, head, val_loader, device, access)
        log = {"epoch": epoch + 1, "train_ce": totals["ce"] / totals["n"],
               "train_ac": totals["ac"] / totals["n"], "lambda_ac": config["lambda_ac"],
               "train_accuracy": totals["correct"] / totals["n"], "validation": val,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - begin,
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0}
        scheduler.step()
        history.append(log)
        save_checkpoint(output / "resume.pt", {
            "config": config, "split_hash": split_hash, "epoch": epoch,
            "model_state": model.state_dict(), "head_state": head.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "loader_rng": generator.get_state(), "access": access.state, "history": history,
        })
        with open(output / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log) + "\n")
        write_json(output / "data_access.json", access.report())
        sync_run(output, config.get("persist_dir"))
        print(json.dumps(log), flush=True)
    stats_loader = make_loader(train_rows, config["stage_dir"], "train", config)
    stats = compute_stats(model, stats_loader, device, access)
    classifier = GaussianClassifier(stats, config["gamma"], config["covariance_jitter"], device)
    distances, labels_all = [], []
    with torch.no_grad():
        for images, labels, ids in val_loader:
            access("calibration", labels, ids)
            _, z = model(images.to(device))
            distances.append(classifier.distances(z).cpu())
            labels_all.append(labels)
    distances = torch.cat(distances)
    threshold = float(torch.quantile(distances.min(1).values, 0.95))
    checkpoint = {"schema_version": 1, "task_id": 0, "method": config["method"],
                  "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                  "class_ids": [0, 1, 2], "class_names": CLASSES[:3], "stats": stats,
                  "config": config, "split_hash": split_hash, "covariance_ddof": 1,
                  "preprocess": {"resize": 256, "crop": 224, "mean": MEAN, "std": STD},
                  "unknown_threshold": threshold, "threshold_source": "validation min-distance quantile 0.95",
                  "selection": "last_epoch", "environment": environment}
    save_checkpoint(output / "checkpoint.pt", checkpoint)
    # Nạp lại representation và classifier, so sánh dự đoán cùng batch.
    loaded = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    restored = Representation().to(device)
    restored.load_state_dict(loaded["model_state"])
    restored.eval()
    restored_classifier = GaussianClassifier(loaded["stats"], config["gamma"], config["covariance_jitter"], device)
    probe = next(iter(val_loader))[0].to(device)
    with torch.no_grad():
        torch.testing.assert_close(classifier.distances(model(probe)[1]),
                                   restored_classifier.distances(restored(probe)[1]))
    write_json(output / "data_access.json", access.report())
    write_json(output / "validation_metrics.json", {
        "gaussian_accuracy": float((distances.argmin(1) == torch.cat(labels_all)).float().mean()),
        "unknown_threshold": threshold, "test_used": False})
    digest = sha256(output / "checkpoint.pt")
    write_json(output / "COMPLETE.json", {"checkpoint_sha256": digest, "task_id": 0,
               "method": config["method"], "evaluated": False})
    sync_run(output, config.get("persist_dir"))
    print(f"Task 0 hoàn tất: {output / 'checkpoint.pt'}", flush=True)
