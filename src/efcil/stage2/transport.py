from __future__ import annotations

from typing import Any

import numpy as np


def _to_np64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def estimate_transport(X_old: Any, X_new: Any, lam: float) -> np.ndarray:
    """Eq.(11) & Eq.(12): Identity-Regularized Linear Transport (nghiệm đóng).
    Bài toán tối ưu:
        min_W  ||X^- W - X^+||_F^2 + λ ||W - I_q||_F^2
    Nghiệm đóng duy nhất:
        Φ = ((X^-)^T X^- + λ I_q)^{-1} ((X^-)^T X^+ + λ I_q)
    Giải trực tiếp hệ phương trình tuyến tính A Φ = B ở độ chính xác float64.
    """
    if lam <= 0:
        raise ValueError(f"Hệ số chính quy hóa lambda phải > 0, nhận được {lam}")
    Xo = _to_np64(X_old)
    Xn = _to_np64(X_new)
    if Xo.shape != Xn.shape or Xo.ndim != 2:
        raise ValueError(f"Kích thước cặp đặc trưng không hợp lệ: {Xo.shape} vs {Xn.shape}")

    q = Xo.shape[1]
    I = np.eye(q, dtype=np.float64)
    A = Xo.T @ Xo + float(lam) * I
    B = Xo.T @ Xn + float(lam) * I
    return np.linalg.solve(A, B)


def select_lambda_heldout(
    X_old_real: Any,
    X_new_real: Any,
    lambda_grid: list[float],
    holdout_ratio: float = 0.2,
    seed: int = 1993,
) -> tuple[float, dict[str, float]]:
    """Mục 4.4: Chọn hệ số chính quy λ độc lập trên tập held-out của các cặp đặc trưng ảnh thật."""
    Xo = _to_np64(X_old_real)
    Xn = _to_np64(X_new_real)
    n = Xo.shape[0]
    if n < 4:
        best = float(lambda_grid[len(lambda_grid) // 2])
        return best, {str(best): 0.0}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, min(n - 1, int(round(n * holdout_ratio))))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    scores: dict[str, float] = {}
    best_lam = float(lambda_grid[0])
    best_mse = float("inf")
    for lam in lambda_grid:
        lam_f = float(lam)
        phi = estimate_transport(Xo[tr_idx], Xn[tr_idx], lam_f)
        pred = Xo[va_idx] @ phi
        mse = float(np.mean((pred - Xn[va_idx]) ** 2))
        scores[str(lam_f)] = mse
        if mse < best_mse:
            best_mse = mse
            best_lam = lam_f

    return best_lam, scores


def frobenius_deviation_from_identity(phi: np.ndarray) -> float:
    I = np.eye(phi.shape[0], dtype=np.float64)
    return float(np.linalg.norm(phi.astype(np.float64) - I, ord="fro"))

