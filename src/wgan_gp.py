"""
WGAN-GP (Model 2).

Generator: same architecture as the vanilla GAN baseline.
Critic:    13 -> 256 -> 512 -> 256 -> 1   (no Sigmoid, no BatchNorm — per WGAN-GP)
           Hidden blocks: Linear + LeakyReLU(0.2) + Dropout(0.3)

Loss: Wasserstein loss + Gradient Penalty (lambda = 10).
Optimiser: Adam(lr=1e-4, betas=(0.0, 0.9))
n_critic = 5 critic updates per generator step.
"""

from __future__ import annotations
import torch
import torch.nn as nn

from gan_baseline import Generator as _GANGenerator


class Generator(_GANGenerator):
    """Reuse the vanilla-GAN generator architecture verbatim."""
    pass


class Critic(nn.Module):
    def __init__(self, input_dim: int = 13, dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        # No BatchNorm — gradient penalty enforces 1-Lipschitz on individual
        # samples and BN couples them; LayerNorm or none is standard.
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
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gradient_penalty(critic: Critic,
                     real: torch.Tensor,
                     fake: torch.Tensor,
                     device: torch.device) -> torch.Tensor:
    """Compute the WGAN-GP gradient penalty term."""
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, device=device).expand_as(real)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    d_interp = critic(interpolated)
    grad_outputs = torch.ones_like(d_interp, device=device)

    gradients = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gp
