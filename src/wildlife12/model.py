import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class Representation(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        # Mặc định không tải weights: inference/resume nạp state_dict đầy đủ.
        if isinstance(weights, str):
            weights = ResNet18_Weights[weights]
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.projector = nn.Linear(512, 64, bias=True)

    def forward(self, images):
        h = self.backbone(images)
        return h, self.projector(h)


def anti_collapse(z, beta=1.0, jitter=1e-4):
    """AdaGauss loss_ac + jitter cho batch nhỏ hơn số chiều."""
    centered = z.float() - z.float().mean(0)
    cov = centered.T @ centered / (len(z) - 1)
    chol = torch.linalg.cholesky(cov + jitter * torch.eye(z.shape[1], device=z.device))
    return -chol.diagonal().clamp(max=beta).mean()
