"""
Neural network architectures for concavity and basin detection.

Ablation variants:
    A0  – BasinNet (no concavity, no ranking)
    A1  – BasinNet + ranking loss
    A2  – BasinNet with frozen ConcavityNet encoder
    A3  – A2 + ranking loss  (FULL model)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ConcavityNet(nn.Module):
    """Stage-1 model: predicts concavity maps from RGB via ResNet-18 encoder."""

    def __init__(self):
        super().__init__()

        backbone = models.resnet18(pretrained=True)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])  # → (B, 512, h, w)

        self.concavity_head = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        out = self.concavity_head(feat)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


class BasinNet(nn.Module):
    """Basin detection network.

    When *pretrained_concavity* is supplied the encoder and concavity head are
    reused (frozen) and only the basin head is trained (A2 / A3 setup).
    Without it a fresh ResNet-18 encoder is used (A0 / A1 setup).
    """

    def __init__(
        self,
        pretrained_concavity: Optional[ConcavityNet] = None,
    ):
        super().__init__()

        if pretrained_concavity is not None:
            self.encoder = pretrained_concavity.encoder
            self.concavity_head = pretrained_concavity.concavity_head

            for p in self.encoder.parameters():
                p.requires_grad = False
            for p in self.concavity_head.parameters():
                p.requires_grad = False
        else:
            backbone = models.resnet18(pretrained=True)
            self.encoder = nn.Sequential(*list(backbone.children())[:-2])
            self.concavity_head = None

        self.basin_head = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        out = self.basin_head(feat)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
