from __future__ import annotations

from typing import Any

import numpy as np


def ncm_filter_features(
    z_adv_old: Any,
    target_old_col_idx: Any,
    mu_old: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eq.(9): Bộ lọc Nearest-Class-Mean dưới mô hình cũ.
    Chỉ chấp nhận mẫu đối kháng nếu lớp cũ có prototype gần nhất trùng với lớp mục tiêu.
    - z_adv_old: [B, S] đặc trưng của x^{(K)} qua mô hình cũ z^{t-1}
    - target_old_col_idx: [B] chỉ số cột (0..C_old-1) của lớp mục tiêu trong mu_old
    - mu_old: [C_old, S]
    Trả về: (accepted_mask [B], nearest_col_idx [B], final_sq_dist [B])
    """
    Z = np.asarray(
        z_adv_old.detach().cpu().numpy() if hasattr(z_adv_old, "detach") else z_adv_old,
        dtype=np.float64,
    )
    M = np.asarray(
        mu_old.detach().cpu().numpy() if hasattr(mu_old, "detach") else mu_old,
        dtype=np.float64,
    )
    tgt = np.asarray(
        target_old_col_idx.detach().cpu().numpy()
        if hasattr(target_old_col_idx, "detach")
        else target_old_col_idx,
        dtype=np.int64,
    )
    diff = Z[:, None, :] - M[None, :, :]          # [B, C_old, S]
    sq_dist = np.sum(diff * diff, axis=2)         # [B, C_old]
    pred_col = np.argmin(sq_dist, axis=1)         # [B]
    final_d2 = sq_dist[np.arange(Z.shape[0]), tgt]
    accepted = pred_col == tgt
    return accepted, pred_col.astype(np.int64), final_d2.astype(np.float32)

