import json
import platform
import random
import subprocess
import sys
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
from wildlife12.training_log import duration, format_progress, log_message


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(rows, root, split, config, train=False, generator=None):
    options = {}
    if config["num_workers"] > 0:
        options["prefetch_factor"] = config.get("prefetch_factor", 2)
        # Chỉ giữ worker của train qua các epoch để giới hạn RAM/process.
        options["persistent_workers"] = train and config.get("persistent_workers", False)
    return DataLoader(
        TaskDataset(rows, root, split, train, config.get("cache_images", False),
                    config.get("cache_max_mb", 2048)),
        batch_size=min(config["batch_size"], len(rows)),
        shuffle=train, num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
        # AC cần batch >= 2; stats/validation/test luôn đọc đủ.
        drop_last=train, worker_init_fn=seed_worker, generator=generator, **options,
    )


def make_optimizer(model, head, config):
    if "backbone_lr" in config:
        # Fine-tune toàn bộ backbone; projector/head mới học với LR riêng.
        params = [
            {"params": model.backbone.parameters(), "lr": config["backbone_lr"]},
            {"params": list(model.projector.parameters()) + list(head.parameters()), "lr": config["lr"]},
        ]
    else:
        # Giữ cấu trúc optimizer để resume checkpoint cũ có một param group.
        params = list(model.parameters()) + list(head.parameters())
    return torch.optim.SGD(params, lr=config["lr"], momentum=config["momentum"],
                           weight_decay=config["weight_decay"])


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
def validate(model, head, loader, device, access, progress=None, log_every=20):
    model.eval()
    head.eval()
    total, correct, loss = 0, 0, 0.0
    begin = time.perf_counter()
    for step, (images, labels, ids) in enumerate(loader, 1):
        access("validation", labels, ids)
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        _, z = model(images)
        logits = head(z)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += int((logits.argmax(1) == labels).sum())
        total += len(labels)
        if progress and (step == 1 or step % log_every == 0 or step == len(loader)):
            progress(format_progress("Valid", step, len(loader), time.perf_counter() - begin,
                                     f"loss {loss / total:.4f} | acc {correct / total:.2%}"))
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
        raise ValueError(f"Run đã hoàn tất: {output}. Checkpoint: {output / 'checkpoint.pt'}. "
                         "Muốn train mới, đổi RUN_NAME rồi chạy lại ô thiết lập và cấu hình.")
    if not resume and any(output.iterdir()):
        if (output / "resume.pt").is_file():
            raise ValueError(f"Run đã có checkpoint: {output / 'resume.pt'}. "
                             "Để tiếp tục, giữ nguyên cấu hình và thêm "
                             f"--resume {output / 'resume.pt'}. "
                             "Muốn train mới, đổi RUN_NAME rồi chạy lại ô thiết lập và cấu hình.")
        raise ValueError(f"Thư mục run không rỗng: {output}; chưa có resume.pt để tiếp tục. "
                         "Đổi RUN_NAME rồi chạy lại ô thiết lập và cấu hình để train mới. "
                         "Các file của run cũ được giữ nguyên.")
    for key in ["epochs", "batch_size", "lr", "gamma", "covariance_jitter", "ac_jitter", "ac_beta"]:
        if config[key] <= 0:
            raise ValueError(f"{key} phải dương")
    if "backbone_lr" in config and config["backbone_lr"] <= 0:
        raise ValueError("backbone_lr phải dương")
    if config.get("backbone_weights") not in (None, "IMAGENET1K_V1"):
        raise ValueError("backbone_weights phải là IMAGENET1K_V1 hoặc null")
    if config["batch_size"] < 2 or config["num_workers"] < 0 or config["lambda_ac"] < 0:
        raise ValueError("Batch >= 2, workers và lambda_ac >= 0")
    log_every = config.get("log_every", 5)
    if not isinstance(log_every, int) or log_every < 1:
        raise ValueError("log_every phải là số nguyên >= 1")
    def report(message, progress=False, *, detail=False, status=False):
        log_message(output / "training.log", message, progress, detail=detail, status=status)

    def progress(message):
        report(message, progress=True)

    report("=" * 88, detail=True)
    report(f"TASK 0 | {config['method']} | seed {config['seed']} | {config['epochs']} epoch")
    report("Chuẩn bị dữ liệu…", status=True)
    report(f"Đọc manifest: {Path(config['data_root']) / config['manifest']}", detail=True)
    manifest = Path(config["data_root"]) / config["manifest"]
    rows = read_manifest(manifest)
    train_rows = task_rows(rows, "train", smoke)
    val_rows = task_rows(rows, "validation", smoke)
    split_hash = sha256(manifest)
    counts = summary(train_rows + val_rows)
    report(f"{'Lớp':<16} {'Train':>8} {'Valid':>8}", detail=True)
    for name in CLASSES[:3]:
        report(f"{name:<16} {counts[f'train/{name}']:>8} {counts[f'validation/{name}']:>8}", detail=True)
    report(f"Tổng: {len(train_rows)} train | {len(val_rows)} validation | test chưa sử dụng", detail=True)
    verify_images = config.get("verify_images", False)
    report(f"Stage ảnh: {config['stage_dir']} | kiểm tra SHA/giải mã trước train={verify_images}", detail=True)
    stage_images(train_rows + val_rows, config["data_root"], config["stage_dir"],
                 progress=progress, verify_images=verify_images)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels_last = config.get("channels_last", False) and device.type == "cuda"
    torch.backends.cudnn.benchmark = config.get("cudnn_benchmark", False) and device.type == "cuda"
    # AC/covariance vẫn dùng FP32 đầy đủ, không bật TF32 cho matmul.
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = make_loader(train_rows, config["stage_dir"], "train", config, True, generator)
    val_loader = make_loader(val_rows, config["stage_dir"], "validation", config)
    if len(train_loader) == 0:
        raise ValueError("Số ảnh train nhỏ hơn batch_size; giảm batch")
    gpu_name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    report(f"{gpu_name} | {len(train_rows)} train · {len(val_rows)} valid | batch {train_loader.batch_size}")
    report(f"workers={config['num_workers']} | AMP={config['amp'] and device.type == 'cuda'}", detail=True)
    report(f"Mỗi epoch: {len(train_loader)} batch train | {len(val_loader)} batch validation | "
           f"batch thực={train_loader.batch_size} | bỏ {len(train_rows) % train_loader.batch_size} ảnh cuối do drop_last", detail=True)
    pretrained = config.get("backbone_weights")
    initialization = f"resume từ {resume}" if resume else (pretrained or "ngẫu nhiên")
    report(f"ResNet-18 | khởi tạo: {initialization} | cập nhật toàn bộ backbone + projector/head")
    if pretrained and not resume:
        report("Nạp weights ImageNet; lần đầu cần tải về cache PyTorch…", status=True)
    model = Representation(weights=None if resume else pretrained).to(device)
    head = nn.Linear(64, 3).to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    report(f"Tăng tốc: channels_last={channels_last} | cudnn_benchmark={torch.backends.cudnn.benchmark} | "
           f"prefetch={config.get('prefetch_factor', 2)} | persistent_workers={train_loader.persistent_workers}", detail=True)
    report(f"Lưu local: {output} | Drive: {config.get('persist_dir') or 'tắt'}", detail=True)
    report(f"Metric train là trung bình từ đầu epoch; loss = CE + {config['lambda_ac']:g} × AC (AC có thể âm)", detail=True)
    report("Validation mỗi epoch dùng head CE; Gaussian được đánh giá sau khi chốt model", detail=True)
    params = list(model.parameters()) + list(head.parameters())
    optimizer = make_optimizer(model, head, config)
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
        report(f"Resume: {resume} | đã xong {start} epoch | tiếp tục epoch {start + 1}")
        if train_loader.persistent_workers:
            report("Worker được tạo lại khi resume; RNG augmentation trong worker không được khôi phục")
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
                   "commit": commit, "deterministic_algorithms": False,
                   "channels_last": channels_last, "cudnn_benchmark": torch.backends.cudnn.benchmark,
                   "worker_rng_restored": False}
    write_json(output / "resolved_config.json", config)
    write_json(output / "environment.json", environment)
    write_json(output / "dataset_snapshot.json", {"split_hash": split_hash, "classes": CLASSES,
               "actual": summary(train_rows + val_rows),
               "targets_per_class": {"train": 1040, "validation": 130, "test": 130}})
    report("[2/4] HUẤN LUYỆN BIỂU DIỄN | chọn checkpoint epoch cuối", detail=True)
    for epoch in range(start, config["epochs"]):
        begin = time.perf_counter()
        learning_rates = f"lr {optimizer.param_groups[-1]['lr']:.6g}"
        if "backbone_lr" in config:
            learning_rates = (f"lr backbone {optimizer.param_groups[0]['lr']:.6g} | "
                              f"projector/head {optimizer.param_groups[-1]['lr']:.6g}")
        report(f"Epoch {epoch + 1:02d}/{config['epochs']:02d} · {learning_rates}")
        model.train()
        head.train()
        totals = Counter()
        metric_sums = torch.zeros(3, device=device)
        data_seconds = 0.0
        previous_batch_end = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for step, (images, labels, ids) in enumerate(train_loader, 1):
            data_seconds += time.perf_counter() - previous_batch_end
            access("train", labels, ids)
            images = images.to(device, non_blocking=True,
                               memory_format=torch.channels_last if channels_last else torch.contiguous_format)
            labels = labels.to(device, non_blocking=True)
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
            totals["n"] += n
            # Gom metric trên GPU; chỉ chuyển về CPU lúc in log.
            metric_sums += torch.stack([ce.detach().float() * n, ac.detach().float() * n,
                                        (logits.argmax(1) == labels).sum().float()])
            if step == 1 or step % log_every == 0 or step == len(train_loader):
                totals["ce"], totals["ac"], totals["correct"] = metric_sums.tolist()
                elapsed = time.perf_counter() - begin
                avg_ce, avg_ac = totals["ce"] / totals["n"], totals["ac"] / totals["n"]
                progress(format_progress("Train", step, len(train_loader), elapsed,
                         f"loss {avg_ce + config['lambda_ac'] * avg_ac:.4f} | "
                         f"acc {totals['correct'] / totals['n']:.2%}"))
            previous_batch_end = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - begin
        val = validate(model, head, val_loader, device, access, progress, log_every)
        log = {"epoch": epoch + 1, "train_ce": totals["ce"] / totals["n"],
               "train_ac": totals["ac"] / totals["n"], "lambda_ac": config["lambda_ac"],
               "train_loss": (totals["ce"] + config["lambda_ac"] * totals["ac"]) / totals["n"],
               "train_accuracy": totals["correct"] / totals["n"], "validation": val,
               "lr": optimizer.param_groups[-1]["lr"],
               "backbone_lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - begin,
               "train_seconds": train_seconds, "data_wait_seconds": data_seconds,
               "train_images_per_second": totals["n"] / train_seconds,
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0}
        scheduler.step()
        best = max([*history, log], key=lambda entry: entry["validation"]["accuracy"])
        log["best_validation_accuracy"] = best["validation"]["accuracy"]
        log["best_validation_epoch"] = best["epoch"]
        history.append(log)
        report(f"loss {log['train_loss']:.4f} → val {val['ce']:.4f} | "
               f"acc {log['train_accuracy']:.2%} → val {val['accuracy']:.2%} | "
               f"best {log['best_validation_accuracy']:.2%} | {duration(log['seconds'])}")
        report("Đang lưu…", status=True)
        save_begin = time.perf_counter()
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
        if config.get("persist_dir"):
            report("Đang đồng bộ Drive…", status=True)
        sync_run(output, config.get("persist_dir"), verbose=False)
        report(f"✓ Đã lưu {'local + Drive' if config.get('persist_dir') else 'local'} "
               f"· {duration(time.perf_counter() - save_begin)}", status=True)
    del train_loader  # Giải phóng worker và cache train trước khi tính stats.
    report("Gaussian & hiệu chỉnh", status=True)
    stats_loader = make_loader(train_rows, config["stage_dir"], "train", config)
    stats = compute_stats(model, stats_loader, device, access, progress=progress, log_every=log_every)
    del stats_loader
    report(f"Đã tính thống kê | số ảnh/lớp={stats['counts'].tolist()}", detail=True)
    classifier = GaussianClassifier(stats, config["gamma"], config["covariance_jitter"], device)
    distances, labels_all = [], []
    report("Đang hiệu chỉnh ngưỡng từ validation...", detail=True)
    calibration_begin = time.perf_counter()
    with torch.no_grad():
        for step, (images, labels, ids) in enumerate(val_loader, 1):
            access("calibration", labels, ids)
            _, z = model(images.to(device))
            distances.append(classifier.distances(z).cpu())
            labels_all.append(labels)
            if step == 1 or step % log_every == 0 or step == len(val_loader):
                progress(format_progress("Hiệu chỉnh", step, len(val_loader),
                                         time.perf_counter() - calibration_begin))
    distances = torch.cat(distances)
    threshold = float(torch.quantile(distances.min(1).values, 0.95))
    gaussian_accuracy = float((distances.argmin(1) == torch.cat(labels_all)).float().mean())
    report(f"Validation Gaussian acc={gaussian_accuracy:.2%} | ngưỡng={threshold:.6f}", detail=True)
    checkpoint = {"schema_version": 1, "task_id": 0, "method": config["method"],
                  "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                  "class_ids": [0, 1, 2], "class_names": CLASSES[:3], "stats": stats,
                  "config": config, "split_hash": split_hash, "covariance_ddof": 1,
                  "preprocess": {"resize": 256, "crop": 224, "mean": MEAN, "std": STD},
                  "unknown_threshold": threshold, "threshold_source": "validation min-distance quantile 0.95",
                  "selection": "last_epoch", "environment": environment}
    report("Đang kiểm tra checkpoint…", status=True)
    save_checkpoint(output / "checkpoint.pt", checkpoint)
    # Nạp lại representation và classifier, so sánh dự đoán cùng batch.
    loaded = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    restored = Representation().to(device)
    if channels_last:
        restored.to(memory_format=torch.channels_last)
    restored.load_state_dict(loaded["model_state"])
    restored.eval()
    restored_classifier = GaussianClassifier(loaded["stats"], config["gamma"], config["covariance_jitter"], device)
    probe = next(iter(val_loader))[0].to(device)
    with torch.no_grad():
        torch.testing.assert_close(classifier.distances(model(probe)[1]),
                                   restored_classifier.distances(restored(probe)[1]))
    write_json(output / "data_access.json", access.report())
    write_json(output / "validation_metrics.json", {
        "gaussian_accuracy": gaussian_accuracy,
        "unknown_threshold": threshold, "test_used": False})
    digest = sha256(output / "checkpoint.pt")
    write_json(output / "COMPLETE.json", {"checkpoint_sha256": digest, "task_id": 0,
               "method": config["method"], "evaluated": False})
    report(f"[OK] Đã nạp lại checkpoint, dự đoán khớp | Gaussian valid acc {gaussian_accuracy:.2%}", detail=True)
    report(f"Checkpoint: {output / 'checkpoint.pt'}", detail=True)
    report(f"Log: {output / 'training.log'} | {output / 'train_log.jsonl'}", detail=True)
    report("HOÀN TẤT TASK 0 | checkpoint epoch cuối | chưa đánh giá test", detail=True)
    if config.get("persist_dir"):
        report("Đang đồng bộ Drive…", status=True)
    sync_run(output, config.get("persist_dir"), verbose=False)
    destination = Path(config.get("persist_dir") or output) / "checkpoint.pt"
    if sys.stdout.isatty():
        print(flush=True)
    print(f"✓ Hoàn tất | Gaussian valid {gaussian_accuracy:.2%}\nCheckpoint: {destination}", flush=True)
