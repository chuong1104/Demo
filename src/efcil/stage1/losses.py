from __future__ import annotations


def anti_collapse_loss(z, eps: float = 1e-3):
    """Regularizer chống sụp đổ chiều (theo hướng AdaGauss).
    LƯU Ý: Chạy ở float32/float64 bên ngoài vùng autocast để đảm bảo ổn định số học.
    Dùng đối xứng hóa + jitter thích nghi để không bao giờ crash Cholesky khi batch nhỏ hoặc gần suy biến.
    """
    import torch

    zf = z.float()
    if zf.shape[0] < 8 or not torch.isfinite(zf).all():
        return zf.new_tensor(0.0)

    centered = zf - zf.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(1, zf.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    eye = torch.eye(zf.shape[1], device=zf.device, dtype=cov.dtype)

    # Thử Cholesky với jitter tăng dần nếu ma trận gần suy biến
    jitter = float(eps)
    for _ in range(5):
        L, info = torch.linalg.cholesky_ex(cov + jitter * eye)
        if int(info.item()) == 0:
            return (1.0 - torch.clamp(torch.diagonal(L), max=1.0)).mean()
        jitter *= 10.0

    # Fallback an toàn tuyệt đối bằng trị riêng (luôn khả vi với ma trận đối xứng)
    eigvals = torch.linalg.eigvalsh(cov + 1e-2 * eye).clamp_min(1e-6)
    return (1.0 - torch.clamp(torch.sqrt(eigvals), max=1.0)).mean()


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

