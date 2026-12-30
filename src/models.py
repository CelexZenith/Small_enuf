"""Model architectures for Small enough (PLAN.md sections 3, 4, 6).

All models accept (B, 3, 128, 128) inputs, expose:
- forward(x) -> logits of shape (B, num_classes)
- forward_features(x) -> penultimate feature vector of shape (B, feat_dim)
- last_conv_layer -> final Conv2d module (for Grad-CAM)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.constants import (
    EXPOSURE_CLASSES,
    FAMILIAR_CLASSES,
    SEALED_CLASSES,
    TUNE_CLASSES,
)

MODEL_NAMES: Tuple[str, ...] = (
    "baseline_cnn",
    "baseline_cnn_bn",
    "edgenet",
    "mobilenet_v3_small_slim",
)


class BaselineCNN(nn.Module):
    """Plain small CNN from scratch with stride-2 stem.

    A0 uses use_bn=False; A1 uses use_bn=True (BatchNorm2d after each conv is the only change).
    """

    def __init__(
        self,
        num_classes: int = len(FAMILIAR_CLASSES),
        use_bn: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_bn = use_bn
        self.feat_dim = 256

        def _conv_block(
            in_c: int,
            out_c: int,
            stride: int = 1,
            pool: bool = False,
        ) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=True),
            ]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            if pool:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            return nn.Sequential(*layers)

        self.stage1 = _conv_block(3, 16, stride=2, pool=False)   # 128 -> 64
        self.stage2 = _conv_block(16, 32, stride=1, pool=True)   # 64 -> 32
        self.stage3 = _conv_block(32, 64, stride=1, pool=True)   # 32 -> 16
        self.stage4 = _conv_block(64, 128, stride=1, pool=True)  # 16 -> 8
        self.stage5 = _conv_block(128, 256, stride=2, pool=False)  # 8 -> 4

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    @property
    def last_conv_layer(self) -> nn.Conv2d:
        return self.stage5[0]  # type: ignore[return-value]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(self.dropout(feats))


class _SqueezeExcite(nn.Module):
    """Compact Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)
        self.gate = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = self.gate(self.fc2(self.act(self.fc1(s))))
        return x * s


class _DSResidualBlock(nn.Module):
    """Depthwise-separable inverted residual block with optional SE."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        expand: int = 3,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        hidden = in_c * expand
        self.use_residual = stride == 1 and in_c == out_c

        layers: list[nn.Module] = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_c, hidden, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.SiLU(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden,
                    hidden,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ]
        )
        if use_se:
            layers.append(_SqueezeExcite(hidden))
        layers.extend(
            [
                nn.Conv2d(hidden, out_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_c),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + out
        return out


class EdgeNet(nn.Module):
    """From-scratch compact CNN using depthwise-separable inverted residuals and SE."""

    def __init__(
        self,
        num_classes: int = len(FAMILIAR_CLASSES),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feat_dim = 256

        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 128 -> 64
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DSResidualBlock(24, 32, stride=2, expand=2, use_se=False),   # 64 -> 32
            _DSResidualBlock(32, 32, stride=1, expand=3, use_se=True),    # 32 -> 32
            _DSResidualBlock(32, 64, stride=2, expand=3, use_se=True),    # 32 -> 16
            _DSResidualBlock(64, 64, stride=1, expand=3, use_se=True),    # 16 -> 16
            _DSResidualBlock(64, 96, stride=2, expand=3, use_se=True),    # 16 -> 8
            _DSResidualBlock(96, 96, stride=1, expand=3, use_se=True),    # 8 -> 8
            _DSResidualBlock(96, 144, stride=2, expand=3, use_se=True),   # 8 -> 4
            _DSResidualBlock(144, 144, stride=1, expand=3, use_se=True),  # 4 -> 4
        )
        self.head_conv = nn.Sequential(
            nn.Conv2d(144, self.feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.feat_dim),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    @property
    def last_conv_layer(self) -> nn.Conv2d:
        return self.head_conv[0]  # type: ignore[return-value]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(self.dropout(feats))


class SlimMobileNetV3Small(nn.Module):
    """MobileNetV3-Small with its 1024-d classifier replaced by Linear(576, num_classes).

    Stock MobileNetV3-Small has 2,542,856 parameters (over the 1M limit).
    Replacing only the final layer still yields 1,527,081 (over the limit).
    Replacing the full classifier gives 932,201 parameters for 9 classes.
    """

    def __init__(
        self,
        num_classes: int = len(FAMILIAR_CLASSES),
        pretrained: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.feat_dim = 576
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat_dim, num_classes),
        )

    @property
    def last_conv_layer(self) -> nn.Conv2d:
        last_conv: nn.Conv2d | None = None
        for m in self.features.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise RuntimeError("No Conv2d layer found in MobileNetV3-Small features.")
        return last_conv

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(feats)


def get_last_conv_layer(model: nn.Module) -> nn.Conv2d:
    """Return the final Conv2d layer of a supported model (for Grad-CAM)."""
    if hasattr(model, "last_conv_layer"):
        return getattr(model, "last_conv_layer")
    last: nn.Conv2d | None = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("Model contains no Conv2d layer.")
    return last


def build_model(
    name: str,
    num_classes: int = len(FAMILIAR_CLASSES),
    pretrained: bool = False,
    dropout: float | None = None,
) -> nn.Module:
    """Factory for the four project architectures."""
    key = name.strip().lower()
    if key == "baseline_cnn":
        if pretrained:
            raise ValueError("BaselineCNN does not support pretrained weights.")
        return BaselineCNN(num_classes=num_classes, use_bn=False, dropout=0.0 if dropout is None else dropout)
    if key == "baseline_cnn_bn":
        if pretrained:
            raise ValueError("BaselineCNN+BN does not support pretrained weights.")
        return BaselineCNN(num_classes=num_classes, use_bn=True, dropout=0.0 if dropout is None else dropout)
    if key == "edgenet":
        if pretrained:
            raise ValueError("EdgeNet does not support pretrained weights.")
        return EdgeNet(num_classes=num_classes, dropout=0.2 if dropout is None else dropout)
    if key in ("mobilenet_v3_small_slim", "mobilenet_v3_small", "slim_mobilenet_v3_small"):
        return SlimMobileNetV3Small(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=0.2 if dropout is None else dropout,
        )
    raise ValueError(f"Unknown model name '{name}'. Expected one of {MODEL_NAMES}.")
