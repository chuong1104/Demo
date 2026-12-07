import hashlib
import io
import random
import shutil
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from wildlife12.manifest import CLASSES, read_manifest
from wildlife12.training_log import format_progress


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def task_rows(rows, split, smoke=False):
    selected = [r for r in rows if r["class_id"] in [0, 1, 2] and r["split"] == split]
    for cid in range(3):
        if sum(r["class_id"] == cid for r in selected) < 2:
            raise ValueError(f"Cần ít nhất 2 ảnh lớp {CLASSES[cid]} trong {split}")
    if smoke:
        # Lấy nguyên nhóm; không cắt giữa một nhóm quan sát.
        limited = []
        for cid in range(3):
            pool = [r for r in selected if r["class_id"] == cid]
            groups = sorted({r["group_id"] for r in pool})
            random.Random(42).shuffle(groups)
            chosen, count = set(), 0
            for group in groups:
                chosen.add(group)
                count += sum(r["group_id"] == group for r in pool)
                if count >= 16:
                    break
            limited.extend(r for r in pool if r["group_id"] in chosen)
        selected = limited
    return selected


def image_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Đường dẫn nằm ngoài DATA_ROOT: {relative}")
    return path


def stage_images(rows, root, destination, progress=None, verify_images=True):
    """Copy ảnh được cấp; tùy chọn kiểm tra SHA và giải mã trước khi train."""
    begin = time.perf_counter()
    for index, row in enumerate(rows, 1):
        source = image_path(root, row["relative_path"])
        target = image_path(destination, row["relative_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        if verify_images:
            if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Ảnh không khớp SHA-256: {target}; kiểm tra/xóa bản cache này")
            with Image.open(target) as im:
                ImageOps.exif_transpose(im).convert("RGB").load()
        if progress and (index == 1 or index % 200 == 0 or index == len(rows)):
            progress(format_progress("Copy ảnh", index, len(rows), time.perf_counter() - begin, unit="ảnh"))


def make_transform(train=False):
    steps = [transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
             transforms.RandomHorizontalFlip()] if train else [
                 transforms.Resize(256), transforms.CenterCrop(224)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class TaskDataset(Dataset):
    def __init__(self, rows, root, split, train=False, cache_images=False, cache_max_mb=2048):
        if not rows or any(r["class_id"] not in [0, 1, 2] or r["split"] != split for r in rows):
            raise ValueError("Task 0 chỉ nhận đúng split và lớp 0, 1, 2")
        self.rows = rows
        self.root = root
        self.transform = make_transform(train)
        self.cached_images = None
        if cache_images:
            paths = [image_path(root, row["relative_path"]) for row in rows]
            size_mb = sum(path.stat().st_size for path in paths) / 1024 ** 2
            if size_mb <= cache_max_mb:
                # Chỉ cache byte ảnh gốc; augmentation vẫn được tạo mới mỗi lần đọc.
                self.cached_images = [path.read_bytes() for path in paths]
                print(f"RAM cache {split}: {len(rows)} ảnh, {size_mb:.0f} MB", flush=True)
            else:
                print(f"RAM cache {split}: {size_mb:.0f} MB vượt giới hạn {cache_max_mb} MB; đọc local SSD", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if row["class_id"] not in [0, 1, 2]:
            raise ValueError("Lớp ngoài Task 0")
        source = (io.BytesIO(self.cached_images[index]) if self.cached_images is not None
                  else image_path(self.root, row["relative_path"]))
        with Image.open(source) as im:
            image = self.transform(ImageOps.exif_transpose(im).convert("RGB"))
        return image, row["class_id"], row["sample_id"]


def summary(rows):
    counts = Counter((r["split"], r["label"]) for r in rows)
    return {f"{split}/{label}": n for (split, label), n in sorted(counts.items())}
