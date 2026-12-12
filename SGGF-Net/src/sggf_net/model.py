"""SGGF-Net encoders, adaptive gates and CORAL ordinal prediction."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from .geometry import DESCRIPTOR_COUNT

BCS_VALUES = tuple(2.0 + 0.25 * index for index in range(7))
MODEL_VARIANTS = (
    "sggf",
    "geometry",
    "mobilenet",
    "resnet18",
    "efficientnet_b0",
    "concat",
    "gated_softmax",
)


class GeometricEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.profile = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.projection = nn.Sequential(
            nn.Linear(32 + DESCRIPTOR_COUNT, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 64),
        )
        self.register_buffer("descriptor_mean", torch.zeros(DESCRIPTOR_COUNT))
        self.register_buffer("descriptor_scale", torch.ones(DESCRIPTOR_COUNT))

    def forward(self, profile: torch.Tensor, descriptors: torch.Tensor) -> torch.Tensor:
        width_features = self.profile(profile.unsqueeze(1))
        scaled = (descriptors - self.descriptor_mean) / self.descriptor_scale
        return self.projection(torch.cat((width_features, scaled), dim=1))


class VisualEncoder(nn.Module):
    def __init__(self, backbone: str, pretrained: bool) -> None:
        super().__init__()
        if backbone == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.features = nn.Sequential(*list(model.children())[:-1])
            channels = model.fc.in_features
        elif backbone == "efficientnet_b0":
            model = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            self.features = nn.Sequential(model.features, model.avgpool)
            channels = model.classifier[-1].in_features
        else:
            model = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            self.features = nn.Sequential(model.features, model.avgpool)
            channels = model.classifier[0].in_features
        self.projection = nn.Linear(channels, 128)

    def forward(self, roi: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(roi).flatten(1))


class AdaptiveGatedFusion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(192, 64), nn.ReLU())
        self.geometry_gate = nn.Linear(64, 64)
        self.visual_gate = nn.Linear(64, 128)
        self.projection = nn.Sequential(
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.Hardswish(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.Hardswish(),
        )

    def forward(self, geometry: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(torch.cat((geometry, visual), dim=1))
        geometry = geometry * self.geometry_gate(hidden).sigmoid()
        visual = visual * self.visual_gate(hidden).sigmoid()
        return self.projection(torch.cat((geometry, visual), dim=1))


class CoralHead(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.score = nn.Linear(in_features, 1, bias=False)
        self.first_bias = nn.Parameter(torch.tensor([0.5]))
        initial_gap = torch.tensor(0.2)
        self.raw_gaps = nn.Parameter(torch.expm1(initial_gap).log().repeat(len(BCS_VALUES) - 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        gaps = F.softplus(self.raw_gaps).cumsum(dim=0)
        biases = torch.cat((self.first_bias, self.first_bias - gaps))
        return self.score(features) + biases


def coral_targets(labels: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(1, len(BCS_VALUES), device=labels.device)
    return (labels.unsqueeze(1) >= thresholds).float()


class SGGFNet(nn.Module):
    """Run the full architecture or a comparison model from the paper."""

    def __init__(self, variant: str = "sggf", *, pretrained: bool = False) -> None:
        super().__init__()
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown model variant: {variant}")
        self.variant = variant
        self.ordinal = variant == "sggf"
        self.geometry = (
            GeometricEncoder() if variant in {"sggf", "geometry", "concat", "gated_softmax"}
            else None
        )
        self.visual = VisualEncoder(variant, pretrained) if variant != "geometry" else None
        self.fusion = AdaptiveGatedFusion() if variant in {"sggf", "gated_softmax"} else None
        channels = {"geometry": 64, "concat": 192, "gated_softmax": 64}.get(variant, 128)
        self.head = CoralHead(64) if self.ordinal else nn.Linear(channels, len(BCS_VALUES))

    def forward(
        self, roi: torch.Tensor, profile: torch.Tensor, descriptors: torch.Tensor
    ) -> torch.Tensor:
        if self.geometry is None:
            return self.head(self.visual(roi))
        geometry = self.geometry(profile, descriptors)
        if self.visual is None:
            return self.head(geometry)
        visual = self.visual(roi)
        fused = self.fusion(geometry, visual) if self.fusion else torch.cat((geometry, visual), dim=1)
        return self.head(fused)

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.ordinal:
            return F.binary_cross_entropy_with_logits(logits, coral_targets(labels))
        return F.cross_entropy(logits, labels)

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        if self.ordinal:
            return (logits > 0).sum(dim=1)
        return logits.argmax(dim=1)
