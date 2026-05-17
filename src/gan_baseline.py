"""
Vanilla GAN baseline (Model 1).

Generator: noise(latent_dim) -> 256 -> 512 -> 256 -> output_dim
  Hidden blocks: Linear + BatchNorm1d + LeakyReLU(0.2)
  Output activation: Tanh

Discriminator: input_dim -> 256 -> 512 -> 256 -> 1
  Hidden blocks: Linear + LeakyReLU(0.2) + Dropout(0.3)
  Output activation: Sigmoid (for BCE loss)
"""

from __future__ import annotations
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100, output_dim: int = 13):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            self._block(latent_dim, 256),
            self._block(256, 512),
            self._block(512, 256),
            nn.Linear(256, output_dim),
            nn.Tanh(),
        )

    @staticmethod
    def _block(in_f: int, out_f: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_f, out_f),
            nn.BatchNorm1d(out_f),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, input_dim: int = 13, dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def weights_init(m: nn.Module) -> None:
    """Helpful Xavier init for stable GAN training."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
