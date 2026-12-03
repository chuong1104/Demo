from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..stats.gaussian import ClassStats


def export_pca_visualization(
    Z_test: np.ndarray,
    y_test: np.ndarray,
    stats_before: ClassStats | None,
    stats_after: ClassStats,
    out_path: str | Path,
    max_classes: int = 8,
    samples_per_class: int = 30,
) -> None:
    """Tính cơ sở PCA 2D trên đặc trưng test và chiếu cả (μ, Σ) trước & sau cập nhật sang 2D.
    CHÚ Ý: PCA 2D chỉ dùng để hiển thị trên trang Transport & Gaussian; phân loại thực tế dùng 64 chiều.
    """
    selected = stats_after.class_ids[:max_classes]
    sel_set = set(selected)
    pts_list, lbl_list = [], []
    for c in selected:
        idx = np.where(y_test == int(c))[0][:samples_per_class]
        if len(idx) > 0:
            pts_list.append(Z_test[idx])
            lbl_list.append(np.full(len(idx), int(c), dtype=np.int64))

    if not pts_list:
        return

    Z_sub = np.concatenate(pts_list, axis=0).astype(np.float64)
    y_sub = np.concatenate(lbl_list, axis=0)
    center = Z_sub.mean(axis=0, keepdims=True)
    # SVD lấy 2 trục chính V: [S, 2]
    _, _, Vt = np.linalg.svd(Z_sub - center, full_matrices=False)
    V = Vt[:2].T  # [S, 2]

    pts_2d = (Z_sub - center) @ V  # [N, 2]

    def _project_stats(st: ClassStats | None):
        if st is None:
            return {}, {}
        means_2d, covs_2d = {}, {}
        id_to_row = {int(cid): i for i, cid in enumerate(st.class_ids)}
        for cid in selected:
            if cid in id_to_row and cid in sel_set:
                r = id_to_row[cid]
                m2 = ((st.mu[r : r + 1] - center) @ V)[0]
                c2 = V.T @ st.Sigma[r] @ V
                means_2d[str(cid)] = m2.tolist()
                covs_2d[str(cid)] = c2.tolist()
        return means_2d, covs_2d

    after_m, after_c = _project_stats(stats_after)
    before_m, before_c = _project_stats(stats_before)

    # Cũng tính mean/cov thực nghiệm trực tiếp của tập test để thấy mức khớp với phân bố thật
    emp_m, emp_c = {}, {}
    for cid in selected:
        p = pts_2d[y_sub == cid]
        if len(p) >= 2:
            emp_m[str(cid)] = p.mean(axis=0).tolist()
            emp_c[str(cid)] = np.cov(p, rowvar=False).tolist()

    payload: dict[str, Any] = {
        "selected_classes": [int(c) for c in selected],
        "points": pts_2d.astype(np.float32),
        "labels": y_sub,
        "after_mean_json": np.array([str(after_m)]),
        "after_cov_json": np.array([str(after_c)]),
        "before_mean_json": np.array([str(before_m)]),
        "before_cov_json": np.array([str(before_c)]),
        "empirical_mean_json": np.array([str(emp_m)]),
        "empirical_cov_json": np.array([str(emp_c)]),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def block_downsample_matrix(mat: np.ndarray, target_size: int = 128) -> np.ndarray:
    """Thu nhỏ ma trận lớn (ví dụ Φ_h 512x512 -> 128x128) bằng trung bình khối để truyền nhanh qua REST."""
    h, w = mat.shape
    if h <= target_size and w <= target_size:
        return mat
    bh = max(1, h // target_size)
    bw = max(1, w // target_size)
    nh, nw = h // bh, w // bw
    trimmed = mat[: nh * bh, : nw * bw]
    return trimmed.reshape(nh, bh, nw, bw).mean(axis=(1, 3))

