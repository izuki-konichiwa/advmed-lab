"""ResNet-18 adapted for 1-channel small medical images with built-in normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import resnet18


class NormalizedResNet18(nn.Module):
    """1-channel ResNet-18 that expects [0, 1] inputs and normalizes internally.

    Putting normalization inside forward() guarantees that adversarial attacks
    operating in [0, 1] pixel space and the classifier use identical scaling.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        mean: float = 0.5,
        std: float = 0.5,
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, 1, 1))

        backbone = resnet18(weights=None, num_classes=num_classes)
        # Use a 3x3 stride-1 stem and skip initial maxpool so 28x28 images keep spatial detail.
        backbone.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        backbone.maxpool = nn.Identity()
        self.backbone = backbone

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute penultimate pooled feature representation for [0, 1] inputs."""
        x = (x - self.mean) / self.std
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for [0, 1] input tensors of shape (N, 1, H, W)."""
        feats = self.forward_features(x)
        return self.backbone.fc(feats)


def build_resnet18_1ch(
    num_classes: int = 2,
    in_channels: int = 1,
    mean: float = 0.5,
    std: float = 0.5,
) -> NormalizedResNet18:
    """Instantiate a 1-channel ResNet-18 classifier expecting [0, 1] inputs."""
    return NormalizedResNet18(
        num_classes=num_classes,
        in_channels=in_channels,
        mean=mean,
        std=std,
    )


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights and training metadata to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[NormalizedResNet18, dict[str, Any]]:
    """Load a saved NormalizedResNet18 checkpoint in eval() mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    metadata = payload.get("metadata", {})
    model = build_resnet18_1ch(
        num_classes=int(metadata.get("num_classes", 2)),
        in_channels=int(metadata.get("in_channels", 1)),
        mean=float(metadata.get("norm_mean", 0.5)),
        std=float(metadata.get("norm_std", 0.5)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, metadata
