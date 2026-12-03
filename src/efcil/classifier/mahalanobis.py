from __future__ import annotations

from typing import Any

import numpy as np


def _to_np64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def precompute_mahalanobis_params(
    mu: Any,
    Sigma: Any,
    gamma: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Eq.(15) & Eq.(16): tính trước μ̂ và R_c^{-1} để suy luận nhanh trên web & camera.
    - Σ̃_c = Σ_c + γ * (tr(Σ_c)/S) * I_S
    - D_c = diag(diag(Σ̃_c))
    - R_c = D_c^{-1/2} Σ̃_c D_c^{-1/2}
    """
    mu_np = _to_np64(mu)           # [C, S]
    Sg_np = _to_np64(Sigma)        # [C, S, S]
    C, S, _ = Sg_np.shape
    I = np.eye(S, dtype=np.float64)[None, :, :]

    traces = np.trace(Sg_np, axis1=1, axis2=2)          # [C]
    v_bar = np.maximum(traces / float(S), 1e-8)         # tránh ma trận 0 suy biến
    Sigma_tilde = Sg_np + gamma * v_bar[:, None, None] * I

    diag_vals = np.diagonal(Sigma_tilde, axis1=1, axis2=2)  # [C, S]
    d_sqrt = np.sqrt(np.maximum(diag_vals, 1e-12))
    R = Sigma_tilde / (d_sqrt[:, :, None] * d_sqrt[:, None, :])
    R = 0.5 * (R + np.swapaxes(R, 1, 2))
    R_inv = np.linalg.inv(R)

    norms = np.linalg.norm(mu_np, axis=1, keepdims=True)
    mu_hat = mu_np / np.maximum(norms, 1e-12)
    return mu_hat.astype(np.float32), R_inv.astype(np.float32)


def mahalanobis_distances(
    z: Any,
    mu_hat: np.ndarray,
    R_inv: np.ndarray,
) -> np.ndarray:
    """Eq.(17): khoảng cách Mahalanobis chuẩn hóa giữa z [B, S] và mọi lớp đã học [C, S]."""
    z_np = np.asarray(z.detach().cpu().numpy() if hasattr(z, "detach") else z, dtype=np.float32)
    if z_np.ndim == 1:
        z_np = z_np[None, :]
    z_norms = np.linalg.norm(z_np, axis=1, keepdims=True)
    z_hat = z_np / np.maximum(z_norms, 1e-12)            # [B, S]
    delta = z_hat[:, None, :] - mu_hat[None, :, :]       # [B, C, S]
    return np.einsum("bcs,cst,bct->bc", delta, R_inv, delta, optimize=True)


class MahalanobisClassifier:
    """Bộ phân loại Mahalanobis nhận biết hiệp phương sai (Eq. 15–17)."""

    def __init__(
        self,
        mu: Any,
        Sigma: Any,
        class_ids: list[int],
        gamma: float = 0.1,
    ):
        self.class_ids = [int(c) for c in class_ids]
        self.gamma = float(gamma)
        self.mu_hat, self.R_inv = precompute_mahalanobis_params(mu, Sigma, gamma=gamma)

    @classmethod
    def from_precomputed(
        cls,
        mu_hat: np.ndarray,
        R_inv: np.ndarray,
        class_ids: list[int],
        gamma: float = 0.1,
    ) -> "MahalanobisClassifier":
        obj = cls.__new__(cls)
        obj.mu_hat = np.asarray(mu_hat, dtype=np.float32)
        obj.R_inv = np.asarray(R_inv, dtype=np.float32)
        obj.class_ids = [int(c) for c in class_ids]
        obj.gamma = float(gamma)
        return obj

    def distances(self, z: Any) -> np.ndarray:
        return mahalanobis_distances(z, self.mu_hat, self.R_inv)

    def predict(self, z: Any, topk: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        D = self.distances(z)                            # [B, C]
        k = min(topk, D.shape[1])
        order = np.argsort(D, axis=1)[:, :k]             # [B, k] chỉ số cột 0..C-1
        vals = np.take_along_axis(D, order, axis=1)      # [B, k]
        cls_arr = np.asarray(self.class_ids, dtype=np.int64)
        pred_class_ids = cls_arr[order]
        return pred_class_ids, vals, D

