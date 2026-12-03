from __future__ import annotations


def build_efcil_net(
    feat_dim: int = 512,
    proj_dim: int = 64,
    pretrained: bool = False,
    cifar_stem: bool = False,
):
    """Khởi tạo ResNet-18 backbone (d=512) + Affine Projector (S=64): z = h P^T + b."""
    import torch.nn as nn
    import torchvision

    class EFCILNet(nn.Module):
        def __init__(self):
            super().__init__()
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.resnet18(weights=weights)
            if cifar_stem:
                net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
                net.maxpool = nn.Identity()
            net.fc = nn.Identity()
            self.backbone = net
            self.projector = nn.Linear(feat_dim, proj_dim, bias=True)
            self.feat_dim = feat_dim
            self.proj_dim = proj_dim

        def forward(self, x):
            h = self.backbone(x)
            z = self.projector(h)
            return h, z

        @property
        def P(self):
            return self.projector.weight

        @property
        def b(self):
            return self.projector.bias

    return EFCILNet()

