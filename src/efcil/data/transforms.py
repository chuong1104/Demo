from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass
class PreprocessSpec:
    resize: int = 256
    crop_size: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    color_space: str = "RGB"

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "PreprocessSpec":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            resize=int(d["resize"]),
            crop_size=int(d["crop_size"]),
            mean=tuple(float(x) for x in d["mean"]),
            std=tuple(float(x) for x in d["std"]),
            color_space=d.get("color_space", "RGB"),
        )


class Preprocessor:
    """Tiền xử lý thống nhất giữa huấn luyện, FastAPI serving và thiết bị Camera Edge."""

    def __init__(self, spec: PreprocessSpec):
        self.spec = spec
        self._mean = np.asarray(spec.mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.asarray(spec.std, dtype=np.float32).reshape(1, 3, 1, 1)

    @classmethod
    def from_json(cls, path: str | Path) -> "Preprocessor":
        return cls(PreprocessSpec.from_json(path))

    def _prepare_one(self, img: Image.Image | np.ndarray) -> np.ndarray:
        if isinstance(img, np.ndarray):
            pil = Image.fromarray(img.astype(np.uint8)).convert("RGB")
        else:
            pil = img.convert("RGB")
        # Resize cạnh ngắn về spec.resize, giữ tỉ lệ khung hình giống torchvision.transforms.Resize(int)
        w, h = pil.size
        target = self.spec.resize
        if w < h:
            new_w, new_h = target, int(round(h * target / w))
        else:
            new_h, new_w = target, int(round(w * target / h))
        if (w, h) != (new_w, new_h):
            pil = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        # Center crop về crop_size x crop_size
        c = self.spec.crop_size
        left = max(0, (new_w - c) // 2)
        top = max(0, (new_h - c) // 2)
        pil = pil.crop((left, top, left + c, top + c))
        arr = np.asarray(pil, dtype=np.float32) / 255.0  # [H, W, 3]
        return np.transpose(arr, (2, 0, 1))              # [3, H, W]

    def __call__(self, images: Iterable[Image.Image | np.ndarray]) -> np.ndarray:
        batch = np.stack([self._prepare_one(im) for im in images], axis=0)
        return (batch - self._mean) / self._std

    def denormalize_to_uint8(self, tensor_chw: np.ndarray) -> np.ndarray:
        """Chuyển tensor [3, H, W] đã normalize về ảnh RGB uint8 [H, W, 3] để trực quan hóa."""
        x = tensor_chw * self._std[0] + self._mean[0]
        x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
        return np.transpose(x, (1, 2, 0))


def build_torchvision_transforms(spec: PreprocessSpec, is_train: bool = False):
    from torchvision import transforms

    if is_train:
        if spec.crop_size <= 64:
            return transforms.Compose([
                transforms.RandomCrop(spec.crop_size, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(spec.mean, spec.std),
            ])
        return transforms.Compose([
            transforms.RandomResizedCrop(spec.crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ])
    return transforms.Compose([
        transforms.Resize(spec.resize),
        transforms.CenterCrop(spec.crop_size),
        transforms.ToTensor(),
        transforms.Normalize(spec.mean, spec.std),
    ])

