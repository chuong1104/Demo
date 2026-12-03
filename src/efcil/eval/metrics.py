from __future__ import annotations

from typing import Any

import numpy as np

from ..classifier.mahalanobis import MahalanobisClassifier
from ..stats.gaussian import ClassStats


def evaluate_variant(
    Z_test: np.ndarray,
    y_test: np.ndarray,
    stats: ClassStats,
    old_classes: list[int],
    new_classes: list[int],
    gamma: float = 0.1,
) -> dict[str, Any]:
    """Đánh giá độ chính xác tổng, lớp cũ (Old), lớp mới (New) và từng lớp."""
    clf = MahalanobisClassifier(stats.mu, stats.Sigma, stats.class_ids, gamma=gamma)
    pred_ids, topk_dists, _ = clf.predict(Z_test, topk=1)
    y_pred = pred_ids[:, 0]
    y_true = np.asarray(y_test, dtype=np.int64)

    overall_acc = float(np.mean(y_pred == y_true) * 100.0) if len(y_true) else 0.0

    old_set = set(int(c) for c in old_classes)
    new_set = set(int(c) for c in new_classes)

    old_mask = np.array([int(y) in old_set for y in y_true], dtype=bool)
    new_mask = np.array([int(y) in new_set for y in y_true], dtype=bool)

    old_acc = float(np.mean(y_pred[old_mask] == y_true[old_mask]) * 100.0) if np.any(old_mask) else None
    new_acc = float(np.mean(y_pred[new_mask] == y_true[new_mask]) * 100.0) if np.any(new_mask) else None

    per_class: dict[str, float] = {}
    for c in stats.class_ids:
        m = y_true == int(c)
        if np.any(m):
            per_class[str(c)] = round(float(np.mean(y_pred[m] == y_true[m]) * 100.0), 2)

    correct_dists = topk_dists[y_pred == y_true, 0]
    open_set_thr = float(np.quantile(correct_dists, 0.95)) if len(correct_dists) >= 5 else 2.0

    return {
        "overall_acc": round(overall_acc, 2),
        "old_acc": round(old_acc, 2) if old_acc is not None else None,
        "new_acc": round(new_acc, 2) if new_acc is not None else None,
        "per_class_acc": per_class,
        "open_set_threshold": round(open_set_thr, 4),
    }


def summarize_incremental_curve(acc_per_task: list[float]) -> dict[str, float]:
    """Tính A_inc (trung bình qua các Task) và A_last (Task cuối cùng)."""
    if not acc_per_task:
        return {"a_inc": 0.0, "a_last": 0.0}
    return {
        "a_inc": round(float(np.mean(acc_per_task)), 2),
        "a_last": round(float(acc_per_task[-1]), 2),
    }

