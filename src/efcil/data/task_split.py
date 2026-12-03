from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TaskSplit:
    dataset: str
    num_tasks: int
    seed: int
    class_order: list[int]
    tasks: list[list[int]]
    class_names: dict[str, str]

    def seen_classes_up_to(self, task_idx_1based: int) -> list[int]:
        out: list[int] = []
        for t in range(task_idx_1based):
            out.extend(self.tasks[t])
        return out

    def task_of_class(self, class_id: int) -> int:
        for idx, cls_list in enumerate(self.tasks, start=1):
            if class_id in cls_list:
                return idx
        raise KeyError(f"Class {class_id} not in split")

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": self.dataset,
                    "num_tasks": self.num_tasks,
                    "seed": self.seed,
                    "class_order": self.class_order,
                    "tasks": self.tasks,
                    "class_names": self.class_names,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "TaskSplit":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        split = cls(
            dataset=d["dataset"],
            num_tasks=int(d["num_tasks"]),
            seed=int(d["seed"]),
            class_order=[int(x) for x in d["class_order"]],
            tasks=[[int(x) for x in t] for t in d["tasks"]],
            class_names={str(k): str(v) for k, v in d.get("class_names", {}).items()},
        )
        split.validate_disjoint()
        return split

    def validate_disjoint(self) -> None:
        seen: set[int] = set()
        for idx, t in enumerate(self.tasks, start=1):
            overlap = seen.intersection(t)
            if overlap:
                raise ValueError(f"Task {idx} bị trùng lớp với các Task trước: {overlap}")
            seen.update(t)


def create_disjoint_split(
    dataset: str,
    num_classes: int,
    num_tasks: int,
    seed: int = 1993,
    class_names: dict[str, str] | None = None,
) -> TaskSplit:
    if num_classes % num_tasks != 0:
        raise ValueError(f"num_classes ({num_classes}) phải chia hết cho num_tasks ({num_tasks})")
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_classes).tolist()
    per_task = num_classes // num_tasks
    tasks = [order[i * per_task : (i + 1) * per_task] for i in range(num_tasks)]
    if class_names is None:
        class_names = {str(i): f"Class_{i:03d}" for i in range(num_classes)}
    split = TaskSplit(
        dataset=dataset,
        num_tasks=num_tasks,
        seed=seed,
        class_order=order,
        tasks=tasks,
        class_names=class_names,
    )
    split.validate_disjoint()
    return split


def filter_indices_by_classes(targets: list[int] | np.ndarray, allowed_classes: list[int]) -> list[int]:
    """Chỉ chọn mẫu thuộc các lớp cho phép (đảm bảo EFCIL không rò rỉ dữ liệu Task cũ)."""
    allowed = set(int(c) for c in allowed_classes)
    return [i for i, y in enumerate(targets) if int(y) in allowed]

