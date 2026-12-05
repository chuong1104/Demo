from __future__ import annotations

import hashlib
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)
QUICK = [
    ["bottle", "bowl", "can", "cup", "plate"],
    ["clock", "keyboard", "lamp", "telephone", "television"],
    ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    ["bear", "leopard", "lion", "tiger", "wolf"],
]


def image_tensor(image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((32, 32))
    return transforms.ToTensor()(image)


def normalize(x):
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def worker_seed(_):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class TaskDataset(Dataset):
    """Copies ONLY current split pixels. No reference to the global CIFAR dataset."""

    def __init__(self, images, labels, augment=False):
        self.images = np.asarray(images, dtype=np.uint8).copy()
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        self.augment = augment
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = Image.fromarray(self.images[i])
        if self.augment:
            image = self.transform(image)
        return transforms.ToTensor()(image), int(self.labels[i])


@dataclass
class TaskData:
    classes: list[int]
    train: TaskDataset
    val: TaskDataset
    manifest: dict


class DatasetManager:
    """Global data belongs to the application/evaluator, never to the learner."""

    def __init__(self, root, seed=1993, val_per_class=50):
        self.seed = int(seed)
        self.val_per_class = int(val_per_class)
        if not 5 <= self.val_per_class <= 100:
            raise ValueError("val_per_class must be between 5 and 100")
        self.train = datasets.CIFAR100(root, train=True, download=True)
        self.test = datasets.CIFAR100(root, train=False, download=True)
        if len(self.train) != 50000 or len(self.test) != 10000:
            raise ValueError("Invalid CIFAR-100 splits")
        self.names = dict(enumerate(self.train.classes))
        self.uploads = {}  # uncommitted draft ONLY; RGB arrays owned by this manager
        self.hashes = set()
        self.train_ids, self.val_ids = {}, {}
        labels = np.asarray(self.train.targets)
        for c in range(100):
            ids = np.flatnonzero(labels == c)
            ids = np.random.default_rng(self.seed + c).permutation(ids)
            self.val_ids[c] = ids[:self.val_per_class].tolist()
            self.train_ids[c] = ids[self.val_per_class:].tolist()

    def plan(self, mode, tasks=10):
        if mode == "sandbox":
            return []
        if mode == "quick":
            return [[self.train.class_to_idx[n] for n in group] for group in QUICK]
        if mode != "benchmark" or tasks not in (10, 20):
            raise ValueError("Benchmark supports T=10 or T=20")
        return np.random.default_rng(self.seed).permutation(100).reshape(tasks, -1).tolist()

    def custom_class(self, name, learned):
        name = unicodedata.normalize("NFKC", name).strip().casefold()
        if not name or len(name) > 80 or name in {n.casefold() for n in self.names.values()}:
            raise ValueError("Tên lớp phải mới, không trống và tối đa 80 ký tự")
        c = max([99, *self.names, *learned]) + 1
        self.names[c] = name
        return c

    def upload(self, c, paths, learned):
        c = int(c)
        if c in learned or c not in self.names:
            raise ValueError("Chỉ nhận ảnh có nhãn cho lớp mới trong draft")
        if len(paths or []) > 500:
            raise ValueError("Tối đa 500 ảnh/lần")
        report = {"accepted": 0, "duplicate": 0, "rejected": []}
        for value in paths or []:
            path = Path(value)
            try:
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    raise ValueError("Định dạng không hỗ trợ")
                if path.stat().st_size > 10 * 1024**2:
                    raise ValueError("Ảnh vượt 10 MiB")
                with Image.open(path) as im:
                    im.load()
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    original_hash = hashlib.sha256(
                        str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    arr = np.asarray(rgb.resize((32, 32))).copy()
                resized_hash = hashlib.sha256(arr.tobytes()).hexdigest()
                # Compare with CIFAR too, so uploaded train cannot duplicate its val/test.
                if not hasattr(self, "cifar_hashes"):
                    self.cifar_hashes = {
                        hashlib.sha256(a.tobytes()).hexdigest()
                        for a in np.concatenate([self.train.data, self.test.data])
                    }
                if (original_hash in self.hashes or resized_hash in self.hashes
                        or resized_hash in self.cifar_hashes):
                    report["duplicate"] += 1
                    continue
                self.hashes.update([original_hash, resized_hash])
                self.uploads.setdefault(c, []).append(arr)
                report["accepted"] += 1
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                report["rejected"].append({"file": path.name, "error": str(exc)})
        return report

    def task(self, classes, learned):
        classes = [int(c) for c in classes]
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("Một task cần ít nhất hai lớp mới khác nhau")
        if set(classes) & set(learned) or not set(classes) <= self.names.keys():
            raise ValueError("Task chứa lớp cũ hoặc ID không hợp lệ")
        train_x, train_y, val_x, val_y, manifest = [], [], [], [], {}
        for c in classes:
            tx, vx = [], []
            if c < 100:
                tx.extend(self.train.data[self.train_ids[c]])
                vx.extend(self.train.data[self.val_ids[c]])
            extra = self.uploads.get(c, [])
            order = np.random.default_rng(self.seed + c).permutation(len(extra))
            nv = max(5, round(len(extra) * 0.2)) if c >= 100 else round(len(extra) * 0.2)
            vx.extend(extra[i] for i in order[:nv])
            tx.extend(extra[i] for i in order[nv:])
            if len(tx) < 20 or len(vx) < 5:
                raise ValueError(f"{self.names[c]}: cần ≥20 train và ≥5 validation (ít nhất 25 ảnh)")
            train_x.extend(tx)
            val_x.extend(vx)
            train_y.extend([c] * len(tx))
            val_y.extend([c] * len(vx))
            manifest[str(c)] = {
                "train_count": len(tx), "val_count": len(vx),
                "cifar_train_ids": self.train_ids.get(c, []),
                "cifar_val_ids": self.val_ids.get(c, []),
                "upload_hashes": [hashlib.sha256(a.tobytes()).hexdigest() for a in extra],
                "warning": "Covariance may be rank deficient" if len(tx) < 65 else None,
            }
        return TaskData(classes, TaskDataset(train_x, train_y, True),
                        TaskDataset(val_x, val_y), manifest)

    def seen_test(self, classes):
        mask = np.isin(self.test.targets, classes)
        return TaskDataset(self.test.data[mask], np.asarray(self.test.targets)[mask])

    def clear_committed(self, classes):
        for c in classes:
            self.uploads.pop(c, None)


def loader(dataset, cfg, shuffle=False, seed=None):
    return DataLoader(dataset, batch_size=int(cfg["batch_size"]), shuffle=shuffle,
                      num_workers=int(cfg.get("workers", 2)), pin_memory=True,
                      worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(int(seed or cfg["seed"])))
