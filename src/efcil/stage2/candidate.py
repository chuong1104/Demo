from __future__ import annotations

from typing import Any

import numpy as np


def select_candidates(Z_old_current: Any, mu_old: Any, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Eq.(5) & Eq.(6): Chọn Top-r ảnh của Task hiện tại gần từng prototype cũ nhất.
    - Z_old_current: [n_t, S] đặc trưng ảnh Task hiện tại qua mô hình cũ z^{t-1}
    - mu_old: [C_old, S] các prototype lớp cũ đã lưu μ_c^{t-1}
    Trả về:
    - idx: [C_old, k] chỉ số ảnh trong tập hiện tại (k = min(r, n_t))
    - dist: [C_old, k] khoảng cách Euclid tương ứng
    """
    Z = np.asarray(
        Z_old_current.detach().cpu().numpy() if hasattr(Z_old_current, "detach") else Z_old_current,
        dtype=np.float64,
    )
    M = np.asarray(
        mu_old.detach().cpu().numpy() if hasattr(mu_old, "detach") else mu_old,
        dtype=np.float64,
    )
    # Khoảng cách Euclid ||z^{t-1}(x_i) - μ_c^{t-1}||_2  -> [C_old, n_t]
    diff = M[:, None, :] - Z[None, :, :]
    D = np.linalg.norm(diff, axis=2)
    k = min(int(r), D.shape[1])
    order = np.argsort(D, axis=1)[:, :k]
    vals = np.take_along_axis(D, order, axis=1)
    return order.astype(np.int64), vals.astype(np.float32)

