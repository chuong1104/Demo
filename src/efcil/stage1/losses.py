from __future__ import annotations


def anti_collapse_loss(z, eps: float = 1e-4):
    """Regularizer chống sụp đổ chiều (theo hướng AdaGauss).
    LƯU Ý: Chạy ở float32 bên ngoài vùng autocast vì có phân rã Cholesky.
    Khi tái hiện chính thức, đối chiếu chi tiết với code gốc AdaGauss.
    """
    import torch

    zf = z.float()
    if zf.shape[0] <= 2:
        return zf.new_tensor(0.0)
    centered = zf - zf.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(1, zf.shape[0] - 1)
    cov = cov + eps * torch.eye(zf.shape[1], device=zf.device, dtype=zf.dtype)
    L = torch.linalg.cholesky(cov)
    return (1.0 - torch.clamp(torch.diagonal(L), max=1.0)).mean()


def build_distiller(proj_dim: int = 64):
    """Learnable distiller ánh xạ biểu diễn hiện tại về biểu diễn mô hình cũ (Eq. 2)."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(proj_dim, proj_dim * 2),
        nn.GELU(),
        nn.Linear(proj_dim * 2, proj_dim),
    )


def kd_loss(distiller, z_new, z_old):
    import torch.nn.functional as F

    return F.mse_loss(distiller(z_new.float()), z_old.detach().float())

