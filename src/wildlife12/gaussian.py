import time

import torch
from torch.nn import functional as F

from wildlife12.training_log import format_progress


@torch.no_grad()
def compute_stats(model, loader, device, access, progress=None, log_every=20):
    model.eval()
    counts = torch.zeros(3, dtype=torch.long)
    means_h = torch.zeros(3, 512, dtype=torch.float64)
    means_z = torch.zeros(3, 64, dtype=torch.float64)
    m2 = torch.zeros(3, 64, 64, dtype=torch.float64)
    begin = time.perf_counter()
    for step, (images, labels, ids) in enumerate(loader, 1):
        access("stats", labels, ids)
        h, z = model(images.to(device))
        h, z = h.cpu().double(), z.cpu().double()
        for c in range(3):
            mask = labels == c
            n = int(mask.sum())
            if n == 0:
                continue
            bh, bz = h[mask], z[mask]
            total = int(counts[c]) + n
            delta = bz.mean(0) - means_z[c]
            centered = bz - bz.mean(0)
            m2[c] += centered.T @ centered + torch.outer(delta, delta) * int(counts[c]) * n / total
            means_h[c] += (bh.mean(0) - means_h[c]) * n / total
            means_z[c] += delta * n / total
            counts[c] = total
        if progress and (step == 1 or step % log_every == 0 or step == len(loader)):
            progress(format_progress("Gaussian", step, len(loader), time.perf_counter() - begin,
                                     f"{int(counts.sum())} ảnh"))
    if (counts < 2).any():
        raise ValueError("Covariance N-1 cần ít nhất 2 ảnh mỗi lớp")
    cov = m2 / (counts[:, None, None] - 1)
    if not all(torch.isfinite(t).all() for t in [means_h, means_z, cov]):
        raise ValueError("Thống kê chứa NaN/Inf")
    projected = model.projector(means_h.float().to(device)).cpu()
    torch.testing.assert_close(projected, means_z.float(), rtol=1e-3, atol=1e-4)
    return {"counts": counts, "backbone_means": means_h.float(),
            "projected_means": means_z.float(),
            "projected_covariances": ((cov + cov.transpose(1, 2)) / 2).float()}


class GaussianClassifier:
    def __init__(self, stats, gamma=1.0, jitter=1e-6, device="cpu"):
        if gamma <= 0 or jitter <= 0:
            raise ValueError("gamma và jitter phải dương")
        self.means = F.normalize(stats["projected_means"].to(device), dim=1)
        cov = stats["projected_covariances"].to(device).clone()
        dim = cov.shape[-1]
        eye = torch.eye(dim, device=device)
        trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
        cov += (gamma * trace / dim)[:, None, None] * eye
        # Jitter cố định, được lưu trong config; covariance gốc không thay đổi.
        cov += jitter * eye
        std = cov.diagonal(dim1=-2, dim2=-1).sqrt()
        correlation = cov / (std[:, :, None] * std[:, None, :])
        self.chol = torch.linalg.cholesky(correlation)

    def distances(self, z):
        delta = F.normalize(z.float(), dim=1)[:, None, :] - self.means[None, :, :]
        solved = torch.linalg.solve_triangular(self.chol, delta.permute(1, 2, 0), upper=False)
        return solved.square().sum(1).T
