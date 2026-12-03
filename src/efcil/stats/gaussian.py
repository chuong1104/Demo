from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _to_np64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


@dataclass
class ClassStats:
    """Thống kê Gaussian gọn cho các lớp đã học:
    - m: [C, d] vector trung bình trong không gian backbone
    - mu: [C, S] prototype (mean) trong không gian sau projector
    - Sigma: [C, S, S] ma trận hiệp phương sai trong không gian sau projector
    """

    m: np.ndarray
    mu: np.ndarray
    Sigma: np.ndarray
    class_ids: list[int]

    def save_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            m=self.m.astype(np.float64),
            mu=self.mu.astype(np.float64),
            Sigma=self.Sigma.astype(np.float64),
            class_ids=np.asarray(self.class_ids, dtype=np.int64),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "ClassStats":
        d = np.load(path)
        return cls(
            m=d["m"].astype(np.float64),
            mu=d["mu"].astype(np.float64),
            Sigma=d["Sigma"].astype(np.float64),
            class_ids=[int(x) for x in d["class_ids"].tolist()],
        )


def compute_new_class_stats(H: Any, Z: Any, y: Any, classes: list[int]) -> ClassStats:
    """Eq.(1): tính thống kê thực nghiệm của các lớp mới trong Task hiện tại."""
    H_np = _to_np64(H)
    Z_np = _to_np64(Z)
    y_np = _to_np64(y).astype(np.int64)

    ms, mus, sigmas = [], [], []
    S = Z_np.shape[1]
    for c in classes:
        mask = y_np == int(c)
        if not np.any(mask):
            raise ValueError(f"Không có mẫu nào của lớp {c} trong batch trích xuất đặc trưng.")
        Hc = H_np[mask]
        Zc = Z_np[mask]
        ms.append(Hc.mean(axis=0))
        mus.append(Zc.mean(axis=0))
        if Zc.shape[0] > 1:
            cov = np.cov(Zc, rowvar=False, ddof=1)
        else:
            cov = np.eye(S, dtype=np.float64) * 1e-4
        cov = 0.5 * (cov + cov.T)
        sigmas.append(cov)

    return ClassStats(
        m=np.stack(ms, axis=0),
        mu=np.stack(mus, axis=0),
        Sigma=np.stack(sigmas, axis=0),
        class_ids=[int(c) for c in classes],
    )


def transport_old_stats(
    old_stats: ClassStats,
    phi_h: Any,
    phi_z: Any,
    P: Any,
    b: Any,
) -> ClassStats:
    """Eq.(13) & Eq.(14):
    - Mean transport: m_c^t = m_c^{t-1} Φ_h,  μ_c^t = m_c^t P_t^T + b_t
    - Covariance transport: Σ_c^t = Φ_z^T Σ_c^{t-1} Φ_z
    """
    ph = _to_np64(phi_h)
    pz = _to_np64(phi_z)
    P_np = _to_np64(P)
    b_np = _to_np64(b).reshape(1, -1)

    m_new = old_stats.m @ ph
    mu_new = m_new @ P_np.T + b_np
    # Σ_c^t = Φ_z^T Σ_c^{t-1} Φ_z cho từng lớp c
    S_new = np.einsum("ij,cjk,kl->cil", pz.T, old_stats.Sigma, pz)
    S_new = 0.5 * (S_new + np.swapaxes(S_new, 1, 2))
    return ClassStats(m=m_new, mu=mu_new, Sigma=S_new, class_ids=list(old_stats.class_ids))


def concat_stats(a: ClassStats, b: ClassStats) -> ClassStats:
    return ClassStats(
        m=np.concatenate([a.m, b.m], axis=0),
        mu=np.concatenate([a.mu, b.mu], axis=0),
        Sigma=np.concatenate([a.Sigma, b.Sigma], axis=0),
        class_ids=list(a.class_ids) + list(b.class_ids),
    )

