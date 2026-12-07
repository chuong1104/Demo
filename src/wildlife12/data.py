import hashlib
import io
import random
import shutil
import tempfile
import threading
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
_STAGE_PROGRESS_SECONDS = 2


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


def _image_context(row, path):
    return (f"{path} | sample_id={row.get('sample_id', row['relative_path'])} | "
            f"split={row.get('split', '?')}")


def _load_rgb(source, row, path):
    try:
        with Image.open(source) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            image.load()
        return image
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(
            f"Không đọc được ảnh: {_image_context(row, path)}; "
            f"{type(exc).__name__}: {exc}. "
            "Chạy check-images --config <config.yaml> để kiểm tra nguồn/cache; "
            "không tự bỏ qua mẫu lỗi."
        ) from exc


def _verify_image(path, row, display_path=None):
    display_path = display_path or path
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError(f"Ảnh không khớp SHA-256: {_image_context(row, display_path)}")
    _load_rgb(io.BytesIO(content), row, display_path)


def _copy_image(source, target, row, verify_images):
    # Chỉ công bố cache sau khi copy và kiểm tra (nếu bật) thành công.
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        shutil.copyfile(source, temp)
        if verify_images:
            _verify_image(temp, row, display_path=source)
        temp.replace(target)
    except (OSError, ValueError, SyntaxError) as exc:
        error_type = OSError if isinstance(exc, OSError) else ValueError
        raise error_type(
            f"Không tạo được cache từ ảnh nguồn: {_image_context(row, source)}; "
            f"cache={target}. {exc}. Kiểm tra/khôi phục ảnh nguồn đúng manifest."
        ) from exc
    finally:
        temp.unlink(missing_ok=True)


def stage_images(rows, root, destination, progress=None, verify_images=True):
    """Copy ảnh được cấp; tùy chọn kiểm tra SHA và giải mã trước khi train."""
    if not rows:
        return
    begin = time.perf_counter()
    # Snapshot bất biến: chỉ luồng copy ghi, luồng báo tiến độ chỉ đọc.
    state = (0, f"Chuẩn bị: {rows[0]['relative_path']}")
    stopped = threading.Event()

    def emit():
        completed, detail = state
        progress(format_progress("Copy ảnh", completed, len(rows),
                                 time.perf_counter() - begin, detail, unit="ảnh"))

    def heartbeat():
        # Vẫn cập nhật nếu một lần đọc Drive/resolve/copy bị chậm.
        while not stopped.wait(_STAGE_PROGRESS_SECONDS):
            emit()

    reporter = None
    if progress:
        emit()
        reporter = threading.Thread(target=heartbeat, daemon=True)
        reporter.start()
    try:
        for index, row in enumerate(rows, 1):
            state = (index - 1, f"Cache local: {row['relative_path']}")
            target = image_path(destination, row["relative_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                state = (index - 1, f"Đường dẫn nguồn: {row['relative_path']}")
                source = image_path(root, row["relative_path"])
                state = (index - 1, f"Đọc nguồn → local: {source}")
                _copy_image(source, target, row, verify_images)
            elif verify_images:
                state = (index - 1, f"Kiểm tra SHA/giải mã: {target}")
                try:
                    _verify_image(target, row)
                except (OSError, ValueError, SyntaxError):
                    source = image_path(root, row["relative_path"])
                    state = (index - 1, f"Cache lỗi; copy và kiểm tra lại nguồn: {source}")
                    if progress:
                        emit()
                    _copy_image(source, target, row, verify_images=True)
            state = (index, f"Đã xử lý: {row['relative_path']}")
    finally:
        stopped.set()
        if reporter:
            reporter.join()
    if progress:
        emit()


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
            else:
                print(f"RAM cache {split}: {size_mb:.0f} MB vượt giới hạn {cache_max_mb} MB; đọc local SSD", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if row["class_id"] not in [0, 1, 2]:
            raise ValueError("Lớp ngoài Task 0")
        path = image_path(self.root, row["relative_path"])
        source = io.BytesIO(self.cached_images[index]) if self.cached_images is not None else path
        image = self.transform(_load_rgb(source, row, path))
        return image, row["class_id"], row["sample_id"]


def summary(rows):
    counts = Counter((r["split"], r["label"]) for r in rows)
    return {f"{split}/{label}": n for (split, label), n in sorted(counts.items())}
