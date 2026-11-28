"""CNN V5.1 candidate architectures fixed by O-T1."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Architecture:
    name: str
    channels: tuple[int, ...]
    pool_after: tuple[int, ...]
    expected_parameters: int


ARCHITECTURES = {
    "A0": Architecture("A0", (16, 32, 64), (1, 2), 23_585),
    "D4": Architecture("D4", (16, 32, 64, 64), (1, 2, 3), 60_641),
    "WIDE": Architecture("WIDE", (32, 64, 128), (1, 2), 93_249),
}


class V51CNN(nn.Module):
    """Input `(batch, 1, 64, 28)`, output one unbounded logit per clip."""

    def __init__(self, architecture: str = "A0", dropout: float = 0.3) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"unknown V5.1 architecture: {architecture}")
        if dropout not in (0.3, 0.5):
            raise ValueError("dropout must be one of the plan's fixed values: 0.3 or 0.5")
        spec = ARCHITECTURES[architecture]
        layers: list[nn.Module] = []
        in_channels = 1
        for block_index, out_channels in enumerate(spec.channels, start=1):
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=False),
            ))
            if block_index in spec.pool_after:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(spec.channels[-1], 1)
        self.architecture = architecture
        self.dropout_probability = float(dropout)
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != spec.expected_parameters:
            raise RuntimeError(
                f"{architecture} parameter count {actual} != frozen {spec.expected_parameters}"
            )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4 or tuple(value.shape[1:]) != (1, 64, 28):
            raise ValueError("V5.1 CNN input must have shape (batch, 1, 64, 28)")
        x = self.features(value)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x)).squeeze(-1)


def parameter_count(architecture: str, dropout: float = 0.3) -> int:
    """Return the model's asserted trainable parameter count."""
    return sum(parameter.numel() for parameter in V51CNN(architecture, dropout).parameters())
