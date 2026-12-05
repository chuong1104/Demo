from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from efcil.stats.gaussian import ClassStats
from efcil.utils import atomic_write_json, get_git_commit
from .data import DatasetManager, image_tensor, normalize
from .learner import (Cancelled, GaussianClassifier, adapt, check_cancel, features, freeze,
                      new_model, representation, stats_bytes, validate_banks)

METHODS = ("no_adapt", "ours", "ours_adv")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def forgetting(previous_rows, current):
    """Rows are per-task accuracies, in percent, against ALL seen classes."""
    if not previous_rows:
        return None
    return float(np.mean([
        max(row[j] for row in previous_rows[j:] if row[j] is not None) - current[j]
        for j in range(len(current) - 1)
    ]))


def environment():
    packages = {}
    for package in ("torch", "torchvision", "numpy", "gradio", "plotly", "pandas", "scikit-learn"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {"python": platform.python_version(), "packages": packages,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            "cuda": torch.version.cuda, "git_commit": get_git_commit()}


class RunManager:
    def __init__(self, config_path):
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        for key in ("epochs_first", "epochs_next", "batch_size", "r", "K", "eta", "lr", "gamma"):
            if float(self.cfg[key]) <= 0:
                raise ValueError(f"Config {key} phải > 0")
        if not self.cfg["lambda_grid"] or min(self.cfg["lambda_grid"]) <= 0:
            raise ValueError("lambda_grid phải chứa các giá trị dương")
        self.root = Path(self.cfg["run_root"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.data = None
        self.run_id, self.manifest, self.model = None, None, None
        self.banks, self.classifiers, self.draft = {}, {}, []
        self.status, self.logs = "Not initialized", []
        device = self.cfg["device"]
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Cần Colab GPU. Runtime → Change runtime type → T4 hoặc L4")
        if device.startswith("cuda"):
            if self.cfg["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError("GPU không hỗ trợ bf16; chọn quick_t4.yaml")
            torch.backends.cuda.matmul.allow_tf32 = bool(self.cfg["tf32"])
            torch.backends.cudnn.allow_tf32 = bool(self.cfg["tf32"])

    def log(self, message):
        self.status = message
        self.logs.append(time.strftime("%H:%M:%S") + " " + message)
        self.logs = self.logs[-300:]
        print(message, flush=True)

    def ensure_data(self):
        if self.data is None:
            self.data = DatasetManager(self.cfg["data_root"], self.cfg["seed"],
                                       self.cfg["val_per_class"])
        return self.data

    @property
    def path(self):
        if not self.run_id:
            raise ValueError("Hãy tạo hoặc mở run trước")
        return self.root / self.run_id

    @property
    def learned(self):
        return self.banks["ours"].class_ids if self.banks else []

    def create_run(self, mode="quick", benchmark_tasks=10):
        with self.lock:
            data = self.ensure_data()
            if mode not in ("quick", "sandbox", "benchmark"):
                raise ValueError("Invalid run mode")
            self.run_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
            cfg = copy.deepcopy(self.cfg)
            cfg["mode"], cfg["benchmark_tasks"] = mode, int(benchmark_tasks)
            # A new run must never inherit a previous sandbox's pixels or custom registry.
            data.uploads.clear()
            data.hashes.clear()
            data.names = dict(enumerate(data.train.classes))
            self.manifest = {
                "schema": 1, "run_id": self.run_id, "config": cfg,
                "config_hash": signature(cfg), "environment": environment(),
                "protocol": "experimental_phase1_not_paper_reproduction",
                "plan": data.plan(mode, int(benchmark_tasks)), "tasks": [], "latest": 0,
                "registry": {str(c): n for c, n in data.names.items()},
                "preprocessing": {"size": 32, "mean": [0.5071, 0.4867, 0.4408],
                                  "std": [0.2675, 0.2565, 0.2761], "exif": True},
            }
            self.model, self.banks, self.classifiers = None, {}, {}
            self.draft = []
            self.path.mkdir(parents=True)
            atomic_write_json(self.path / "manifest.json", self.manifest)
            self.log(f"Run {self.run_id} · {mode} · cấu hình thử nghiệm, chưa xác minh protocol paper")
        return self.run_id

    def run_list(self):
        return sorted(p.name for p in self.root.iterdir() if (p / "manifest.json").exists())

    def checkpoint(self, task_index=None):
        index = self.manifest["latest"] if task_index is None else int(task_index)
        if not 1 <= index <= self.manifest["latest"]:
            raise ValueError("Checkpoint chưa commit hoặc task ID không hợp lệ")
        path = self.path / "checkpoints" / f"task_{index:03d}"
        meta = read_json(path / "checkpoint_manifest.json")
        if meta["schema"] != 1 or meta["config_hash"] != self.manifest["config_hash"]:
            raise ValueError("Checkpoint schema/config mismatch")
        for filename, checksum in meta["checksums"].items():
            if filename not in ("weights.pt", "banks.pt", "details.json"):
                raise ValueError("Unexpected checkpoint member")
            if digest(path / filename) != checksum:
                raise ValueError(f"Checksum mismatch: {filename}")
        return path, meta

    def load_snapshot(self, index=None):
        path, meta = self.checkpoint(index)
        model = new_model().to(self.cfg["device"])
        model.load_state_dict(torch.load(path / "weights.pt", map_location=self.cfg["device"],
                                         weights_only=True))
        banks = self.load_banks(index)
        return freeze(model), banks, read_json(path / "details.json")

    def load_banks(self, index=None):
        path, _ = self.checkpoint(index)
        raw = torch.load(path / "banks.pt", map_location="cpu", weights_only=True)
        banks = {m: ClassStats(v["m"].numpy(), v["mu"].numpy(), v["Sigma"].numpy(),
                               v["class_ids"]) for m, v in raw.items()}
        validate_banks(banks)
        return banks

    def open_run(self, run_id):
        with self.lock:
            # Server-side allowlist; no user supplied arbitrary checkpoint paths.
            if run_id not in self.run_list():
                raise ValueError("Run không tồn tại trong run_root")
            manifest = read_json(self.root / run_id / "manifest.json")
            if manifest["schema"] != 1 or signature(manifest["config"]) != manifest["config_hash"]:
                raise ValueError("Invalid manifest")
            # Hardware/path may change after reconnect; learning config must match.
            ignore = {"device", "precision", "tf32", "batch_size", "workers", "data_root", "run_root",
                      "mode", "benchmark_tasks"}
            for key, value in manifest["config"].items():
                if key not in ignore and self.cfg.get(key) != value:
                    raise ValueError(f"Config khác tại {key}. Mở bằng config đã lưu của run")
            self.ensure_data()
            prior = (self.run_id, self.manifest, self.model, self.banks, self.classifiers, self.draft)
            try:
                self.run_id, self.manifest = run_id, manifest
                self.model, self.banks = None, {}
                if manifest["latest"]:
                    self.model, self.banks, _ = self.load_snapshot()
                self.classifiers = {m: GaussianClassifier(b, self.cfg["gamma"]) for m, b in self.banks.items()}
                self.data.names = {int(c): n for c, n in manifest["registry"].items()}
                self.data.uploads.clear()
                self.data.hashes.clear()
                # Hash-only history prevents relabeling old uploaded pixels as a new class.
                for i in range(1, manifest["latest"] + 1):
                    saved_details = read_json(self.checkpoint(i)[0] / "details.json")
                    for split in saved_details["split"].values():
                        if isinstance(split, dict):
                            self.data.hashes.update(split.get("upload_hashes", []))
                self.draft = []
                draft_file = self.path / "draft.json"
                if draft_file.exists():
                    draft = read_json(draft_file)
                    self.draft = [c for c in draft["classes"] if c not in self.learned]
                    self.data.names.update({int(c): n for c, n in draft["registry"].items()})
                    pixels = self.path / "draft_uploads.npz"
                    if pixels.exists():
                        with np.load(pixels, allow_pickle=False) as z:
                            for c in self.draft:
                                if str(c) in z:
                                    self.data.uploads[c] = list(z[str(c)])
                                    self.data.hashes.update(hashlib.sha256(a.tobytes()).hexdigest()
                                                            for a in z[str(c)])
                    # Repair a disconnect immediately after publishing a commit, before cleanup.
                    if set(draft["classes"]) & set(self.learned):
                        if self.draft:
                            self.save_draft()
                        else:
                            draft_file.unlink(missing_ok=True)
                            pixels.unlink(missing_ok=True)
            except Exception:
                (self.run_id, self.manifest, self.model, self.banks, self.classifiers, self.draft) = prior
                raise
            self.log(f"Đã mở {run_id} · model v{manifest['latest']:03d}")

    def set_draft(self, classes):
        with self.lock:
            if self.manifest["config"]["mode"] != "sandbox":
                raise ValueError("Chỉ Sandbox cho phép chọn lớp tùy ý")
            classes = [int(c) for c in classes]
            if set(classes) & set(self.learned) or not set(classes) <= self.data.names.keys():
                raise ValueError("Không thể thêm ảnh hoặc train lại lớp đã học")
            self.draft = list(dict.fromkeys(classes))
            self.save_draft()

    def save_draft(self):
        atomic_write_json(self.path / "draft.json", {"classes": self.draft,
                          "registry": {str(c): n for c, n in self.data.names.items()}})
        # Uncommitted upload data only; deleted after successful commit.
        dst = self.path / "draft_uploads.npz"
        with open(dst.with_suffix(".tmp"), "wb") as f:
            np.savez_compressed(f, **{str(c): np.asarray(a) for c, a in self.data.uploads.items()
                                     if c in self.draft})
        os.replace(dst.with_suffix(".tmp"), dst)

    def next_classes(self):
        if self.manifest["config"]["mode"] == "sandbox":
            return self.draft
        plan = self.manifest["plan"]
        if self.manifest["latest"] >= len(plan):
            raise ValueError("Đã hoàn thành tất cả task trong plan")
        return plan[self.manifest["latest"]]

    def validate_draft(self):
        task = self.data.task(self.next_classes(), self.learned)
        return {"classes": task.classes, "train": len(task.train), "val": len(task.val),
                "splits": task.manifest}

    def train_next_task(self):
        # RLock also protects inference/load/draft; cancel uses a separate Event.
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Một job khác đang ghi model")
        committed = False
        try:
            self.cancel.clear()
            if not self.manifest:
                raise ValueError("Hãy tạo run trước")
            task = self.data.task(self.next_classes(), self.learned)
            index = self.manifest["latest"] + 1
            pending = self.path / "pending" / f"task_{index:03d}"
            pending.mkdir(parents=True, exist_ok=True)
            task_key = signature({"split": task.manifest, "config": self.manifest["config_hash"]})
            key_file = pending / "input.json"
            if key_file.exists() and read_json(key_file)["signature"] != task_key:
                raise ValueError("Draft khác job đã lưu. Khôi phục draft cũ hoặc tạo run mới")
            atomic_write_json(key_file, {"signature": task_key})
            self.log(f"Prepare task {index} · classes {task.classes}")
            if self.cfg["device"].startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            model, teacher, history = representation(self.model, task, self.cfg, index,
                                                       pending, self.cancel, self.log)
            s1_seconds = time.monotonic() - started
            stage2_start = time.monotonic()
            initial = self.banks if self.banks else dict.fromkeys(METHODS)
            banks, diagnostics, matrices = adapt(teacher, model, task, initial,
                                                  self.cfg, self.cancel, self.log)
            # Store raw statistics as FP32, 18,688 bytes/class. Linear algebra was FP64.
            for bank in banks.values():
                bank.m = bank.m.astype(np.float32)
                bank.mu = bank.mu.astype(np.float32)
                bank.Sigma = bank.Sigma.astype(np.float32)
            validate_banks(banks)
            classifiers = {m: GaussianClassifier(b, self.cfg["gamma"]) for m, b in banks.items()}
            check_cancel(self.cancel)
            details = {"task": index, "classes": task.classes, "split": task.manifest,
                       "runtime": environment(),
                       "runtime_config": {k: self.cfg[k] for k in ("precision", "batch_size", "workers", "tf32")},
                       "epochs": history, "diagnostics": diagnostics,
                       "timing": {"stage1": s1_seconds, "stage2": time.monotonic() - stage2_start},
                       "stats_bytes": {m: stats_bytes(b) for m, b in banks.items()},
                       "historical_train_images_in_learner": 0,
                       "peak_vram": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                       "inference_jitter": {m: c.jitter for m, c in classifiers.items()}}
            self.log("Commit · xác minh weights/bank trước khi cập nhật latest")
            self.commit(index, model, banks, details)
            self.model, self.banks, self.classifiers = model, banks, classifiers
            committed = True
            self.data.clear_committed(task.classes)
            self.draft = []
            for filename in ("draft.json", "draft_uploads.npz"):
                (self.path / filename).unlink(missing_ok=True)
            # Directory is fixed under the selected run; never user supplied.
            shutil.rmtree(pending)
            del teacher, task
            self.log(f"Ready · model v{index:03d} đã commit; đang đánh giá độc lập")
            try:
                self.evaluate()
            except Exception as exc:
                self.log(f"Model đã commit. Evaluation lỗi, có thể Retry Evaluate: {exc}")
            self.log(f"Ready · model v{index:03d}")
        except torch.cuda.OutOfMemoryError:
            self.log("GPU OOM; checkpoint cũ được giữ. Dùng preset T4/batch nhỏ hơn rồi mở lại run")
            raise
        except Exception as exc:
            self.log(f"{'Ready' if committed else 'Failed/Cancelled'} · {exc}")
            raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.lock.release()

    def commit(self, index, model, banks, details):
        # Assemble on Colab ephemeral disk, then copy/verify before publishing pointer on Drive.
        with tempfile.TemporaryDirectory(prefix="cv_commit_") as temp:
            local = Path(temp)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, local / "weights.pt")
            torch.save({m: {"m": torch.from_numpy(b.m), "mu": torch.from_numpy(b.mu),
                             "Sigma": torch.from_numpy(b.Sigma), "class_ids": b.class_ids}
                        for m, b in banks.items()}, local / "banks.pt")
            atomic_write_json(local / "details.json", details)
            checksums = {n: digest(local / n) for n in ("weights.pt", "banks.pt", "details.json")}
            meta = {"schema": 1, "task": index, "checksums": checksums,
                    "config_hash": self.manifest["config_hash"]}
            atomic_write_json(local / "checkpoint_manifest.json", meta)
            dest = self.path / "checkpoints" / f"task_{index:03d}"
            # An interrupted, unpublished copy may exist. Published versions are immutable.
            if index <= self.manifest["latest"]:
                raise ValueError("Cannot overwrite committed checkpoint")
            dest.mkdir(parents=True, exist_ok=True)
            for source in local.iterdir():
                shutil.copyfile(source, dest / source.name)
            for name, checksum in checksums.items():
                if digest(dest / name) != checksum:
                    raise IOError("Drive copy verification failed; latest unchanged")
            updated = copy.deepcopy(self.manifest)
            updated["latest"] = index
            updated["tasks"].append(details["classes"])
            updated["registry"] = {str(c): n for c, n in self.data.names.items()}
            atomic_write_json(self.path / "manifest.json", updated)
            self.manifest = updated

    def evaluations(self):
        if not self.run_id:
            return []
        return [read_json(p) for p in sorted((self.path / "metrics").glob("task_*.json"))]

    def evaluate(self, index=None):
        with self.lock:
            if self.model is None:
                raise ValueError("Chưa có model")
            index = int(index or self.manifest["latest"])
            model, banks, details = self.load_snapshot(index)
            test = self.data.seen_test(banks["ours"].class_ids)
            if not len(test):
                raise ValueError("Chưa có test độc lập; custom classes hiển thị N/A")
            started = time.monotonic()
            self.cancel.clear()
            _, z, y = features(model, test, self.cfg, self.cancel)
            previous = {r["task"]: r for r in self.evaluations() if r["task"] < index}
            results, per_class, artifacts = {}, [], {}
            groups = self.manifest["tasks"][:index]
            for method, bank in banks.items():
                clf = GaussianClassifier(bank, self.cfg["gamma"])
                pred, _ = clf.predict(z)
                correct = pred[:, 0] == y
                task_acc = [float(correct[np.isin(y, group)].mean() * 100)
                            if np.isin(y, group).any() else None for group in groups]
                rows = [previous[i]["methods"][method]["task_accuracy"]
                        for i in range(1, index) if i in previous]
                complete = len(rows) == index - 1 and all(
                    task_acc[j] is not None and all(row[j] is not None for row in rows[j:])
                    for j in range(index - 1))
                acc = float(correct.mean() * 100)
                old_mask = np.isin(y, sum(groups[:-1], []))
                pcs = []
                for cid in bank.class_ids:
                    mask = y == cid
                    a = float(correct[mask].mean() * 100) if mask.any() else None
                    pcs.append(a)
                    per_class.append({"run_id": self.run_id, "task": index, "method": method,
                                      "class_id": cid, "n_test": int(mask.sum()),
                                      "correct": int(correct[mask].sum()), "accuracy": a})
                results[method] = {
                    "accuracy": acc, "old_acc": float(correct[old_mask].mean() * 100) if old_mask.any() else None,
                    "new_acc": task_acc[-1], "task_accuracy": task_acc,
                    "forgetting": forgetting(rows, task_acc) if complete and index > 1 else None,
                    "a_inc_to_date": float(np.mean([previous[i]["methods"][method]["accuracy"]
                                                    for i in range(1, index)] + [acc])) if complete else None,
                    "macro_accuracy": float(np.mean([a for a in pcs if a is not None])),
                    "topk_accuracy": float(np.any(pred == y[:, None], axis=1).mean() * 100),
                    "n_samples": len(y), "n_seen_classes": len(bank.class_ids),
                    "n_classes_with_test": sum(a is not None for a in pcs),
                    "stats_bytes": stats_bytes(bank), "gamma": self.cfg["gamma"],
                    "inference_jitter": clf.jitter,
                }
                artifacts[method] = confusion_matrix(y, pred[:, 0], labels=bank.class_ids).tolist()
            output = self.path / "evaluator_artifacts" / f"task_{index:03d}"
            output.mkdir(parents=True, exist_ok=True)
            atomic_write_json(output / "confusion.json", artifacts)
            csv_rows(output / "per_class.csv", per_class)
            self.feature_artifacts(z, y, banks, index, output)
            record = {"run_id": self.run_id, "task": index, "methods": results,
                      "evaluation_sec": time.monotonic() - started}
            atomic_write_json(self.path / "metrics" / f"task_{index:03d}.json", record)
            self.export_report()
            return record

    def feature_artifacts(self, z, y, banks, index, output):
        # Evaluator-only reference, one shared PCA basis per transition, no feedback to learner.
        pca = PCA(n_components=2, svd_solver="full").fit(z)
        basis = pca.components_.T
        stale = self.load_banks(index - 1)["ours"].__dict__ if index > 1 else None
        bank = banks["ours"]
        plot = {"basis_id": f"{self.run_id}/task_{index:03d}/test_reference_pca",
                "basis": basis.tolist(), "center": pca.mean_.tolist(), "classes": []}
        for col, cid in enumerate(bank.class_ids):
            selected = z[y == cid]
            if not len(selected):
                continue
            entry = {"class_id": cid, "n_test": len(selected),
                     "points": pca.transform(selected[:30]).tolist(),
                     "mean": ((bank.mu[col] - pca.mean_) @ basis).tolist(),
                     "covariance_2d": (basis.T @ bank.Sigma[col] @ basis).tolist(),
                     "covariance": bank.Sigma[col].tolist(),
                     "eigenvalues": np.linalg.eigvalsh(bank.Sigma[col]).tolist(),
                     "mean_error": float(np.linalg.norm(bank.mu[col] - selected.mean(0)))}
            if stale is not None and cid in stale["class_ids"]:
                j = stale["class_ids"].index(cid)
                entry.update(stale_mean=((stale["mu"][j] - pca.mean_) @ basis).tolist(),
                             stale_covariance=stale["Sigma"][j].tolist(),
                             stale_covariance_2d=(basis.T @ stale["Sigma"][j] @ basis).tolist(),
                             stale_mean_error=float(np.linalg.norm(stale["mu"][j] - selected.mean(0))))
            plot["classes"].append(entry)
        atomic_write_json(output / "features.json", plot)

    def predict(self, image, method="ours", index=None):
        with self.lock:
            if self.model is None or image is None:
                raise ValueError("Cần model đã commit và ảnh đầu vào")
            if method not in METHODS:
                raise ValueError("Invalid method")
            started = time.perf_counter()
            if index is None or int(index) == self.manifest["latest"]:
                model, clf = self.model, self.classifiers[method]
                version = self.manifest["latest"]
            else:
                model, banks, _ = self.load_snapshot(int(index))
                clf = GaussianClassifier(banks[method], self.cfg["gamma"])
                version = int(index)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            with torch.no_grad():
                _, z = model(normalize(image_tensor(image)[None].to(self.cfg["device"])))
            ids, distances = clf.predict(z.cpu().numpy())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return {"model_version": version, "method": method,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "candidate_classes": clf.ids.tolist(), "closed_set": True,
                    "topk": [{"class_id": int(c), "name": self.data.names[int(c)],
                              "squared_mahalanobis_distance": float(d)}
                             for c, d in zip(ids[0], distances[0])]}

    def export_report(self):
        records = self.evaluations()
        out = self.path / "exports"
        out.mkdir(exist_ok=True)
        rows, epochs, transports, adversarial = [], [], [], []
        for index in range(1, self.manifest["latest"] + 1):
            details = read_json(self.checkpoint(index)[0] / "details.json")
            epochs.extend(details["epochs"])
            for m, diag in details["diagnostics"].items():
                for space in ("h", "z"):
                    transports.extend({"task": index, "method": m, "space": space, **score,
                                       "chosen_lambda": diag[f"lambda_{space}"],
                                       "condition_number": diag[f"condition_{space}"],
                                       "n_real": diag["n_real"], "n_adv": diag["n_adv"]}
                                      for score in diag[f"scores_{space}"])
                adversarial.extend({"task": index, "method": m,
                                    **{k: v for k, v in a.items() if k != "loss_trace"}}
                                   for a in diag["adversarial"])
        for record in records:
            for m, result in record["methods"].items():
                rows.append({"run_id": self.run_id, "task_id": record["task"], "method": m,
                             "seed": self.cfg["seed"], "split": "test", **{
                                 k: v for k, v in result.items() if not isinstance(v, list)}})
        csv_rows(out / "metrics.csv", rows)
        csv_rows(out / "epochs.csv", epochs)
        csv_rows(out / "transport.csv", transports)
        csv_rows(out / "adversarial_summary.csv", adversarial)
        pcs = []
        for p in sorted((self.path / "evaluator_artifacts").glob("*/per_class.csv")):
            with open(p, encoding="utf-8") as f:
                pcs.extend(csv.DictReader(f))
        csv_rows(out / "per_class.csv", pcs)
        atomic_write_json(out / "report.json", {"manifest": self.manifest, "evaluations": records})
        report = (f"# Continual Vision — {self.run_id}\n\n"
                  "Experimental Phase 1; chưa xác minh tái lập paper.\n\n"
                  "Stage I: CE + MSE feature distillation (MLP GELU) + Cholesky anti-collapse.\n\n"
                  "So sánh Stage II dùng chung Stage I, mỗi method giữ bank riêng.\n\n"
                  "Closed-set; không có Unknown detection. Test chỉ chạy sau commit.\n\n"
                  "0 ảnh train lịch sử trong learner; dataset cache thuộc DatasetManager.\n\n"
                  "Custom classes không có test độc lập: N/A; coverage được báo riêng.\n\n"
                  f"Committed tasks: {self.manifest['latest']}. Xem metrics.csv và report.json.\n")
        (out / "report.md").write_text(report, encoding="utf-8")
        if records:
            from .plots import all_plots
            plot_dir = out / "plots"
            plot_dir.mkdir(exist_ok=True)
            for i, figure in enumerate(all_plots(self), 1):
                figure.write_html(plot_dir / f"V{i:02d}.html", include_plotlyjs=True)
        archive = shutil.make_archive(str(self.path / "phase1_report"), "zip", out)
        return archive
