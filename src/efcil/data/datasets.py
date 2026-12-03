from __future__ import annotations

from pathlib import Path

from .task_split import filter_indices_by_classes
from .transforms import PreprocessSpec, build_torchvision_transforms


def get_cifar100_task_dataset(
    data_root: str | Path,
    allowed_classes: list[int],
    spec: PreprocessSpec,
    train: bool = True,
    eval_transform_on_train: bool = False,
    download: bool = True,
):
    from torch.utils.data import Subset
    from torchvision.datasets import CIFAR100

    tfm = build_torchvision_transforms(spec, is_train=(train and not eval_transform_on_train))
    base = CIFAR100(root=str(data_root), train=train, transform=tfm, download=download)
    indices = filter_indices_by_classes(base.targets, allowed_classes)
    return Subset(base, indices)


def get_cub200_task_dataset(
    data_root: str | Path,
    allowed_classes: list[int],
    spec: PreprocessSpec,
    train: bool = True,
    eval_transform_on_train: bool = False,
):
    """Đọc cấu trúc chuẩn CUB_200_2011 (images.txt, image_class_labels.txt, train_test_split.txt)."""
    from PIL import Image
    from torch.utils.data import Dataset

    cub_dir = Path(data_root) / "CUB_200_2011"
    if not cub_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục {cub_dir}. Trên Colab hãy giải nén CUB_200_2011.tgz từ Google Drive vào /content/data."
        )

    img_paths: dict[int, str] = {}
    with open(cub_dir / "images.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx_s, rel = line.strip().split()
            img_paths[int(idx_s)] = rel

    labels: dict[int, int] = {}
    with open(cub_dir / "image_class_labels.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx_s, cls_s = line.strip().split()
            labels[int(idx_s)] = int(cls_s) - 1  # chuyển từ 1..200 về 0..199

    is_train_flag: dict[int, bool] = {}
    with open(cub_dir / "train_test_split.txt", "r", encoding="utf-8") as f:
        for line in f:
            idx_s, flag_s = line.strip().split()
            is_train_flag[int(idx_s)] = flag_s == "1"

    allowed = set(int(c) for c in allowed_classes)
    samples: list[tuple[Path, int]] = []
    for img_id, rel_path in img_paths.items():
        if is_train_flag[img_id] == train and labels[img_id] in allowed:
            samples.append((cub_dir / "images" / rel_path, labels[img_id]))

    tfm = build_torchvision_transforms(spec, is_train=(train and not eval_transform_on_train))

    class _CUBSubset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx: int):
            p, y = self.items[idx]
            img = Image.open(p).convert("RGB")
            return self.transform(img), y

    return _CUBSubset(samples, tfm)

