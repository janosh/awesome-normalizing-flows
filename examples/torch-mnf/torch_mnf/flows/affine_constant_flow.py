"""Affine flows with learned per-dimension constants (NICE scaling, Glow ActNorm)."""

from __future__ import annotations

import torch
from torch import nn


class AffineConstantFlow(nn.Module):
    """Scale and shift the flow by (learned) constants per dimension.

    The only reason to have this layer is that the NICE paper defines a scaling-only
    layer which is a special case of this where t is zero (shift=False).
    """

    def __init__(self, dim: int, *, scale: bool = True, shift: bool = True) -> None:
        """Initialize learnable scale s and shift t (fixed at zero if disabled)."""
        super().__init__()
        self.s = nn.Parameter(torch.randn(1, dim)) if scale else torch.zeros(1, dim)
        self.t = nn.Parameter(torch.randn(1, dim)) if shift else torch.zeros(1, dim)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map z -> x and return the log abs det of the Jacobian."""
        x = z * torch.exp(self.s) + self.t
        log_det = torch.sum(self.s, dim=1)
        return x, log_det

    def inverse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map x -> z and return the log abs det of the inverse Jacobian."""
        z = (x - self.t) * torch.exp(-self.s)
        log_det = torch.sum(-self.s, dim=1)
        return z, log_det


class ActNormFlow(AffineConstantFlow):
    """AffineConstantFlow with activation normalization.

    Similar to batch normalization, this uses a data-dependent initialization, where
    on the very first batch we cleverly initialize the scale and translate function
    (s, t) so that the output is unit Gaussian. After initialization, the scale and
    bias are treated as regular trainable params that are data independent. See Glow
    paper sec. 3.1. https://arxiv.org/abs/1807.03039.
    """

    def __init__(self, dim: int, *, scale: bool = True, shift: bool = True) -> None:
        """Initialize the flow, deferring data-dependent init to the first batch."""
        super().__init__(dim, scale=scale, shift=shift)
        self.data_dep_init_done = False

    def inverse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map x -> z, using the first batch to initialize s and t."""
        if self.data_dep_init_done is False:
            if not all(self.s.squeeze() == 0):
                self.s.data = x.std(dim=0, keepdim=True).log().detach()
            if not all(self.t.squeeze() == 0):
                self.t.data = (x * self.s.exp()).mean(dim=0, keepdim=True).detach()
            self.data_dep_init_done = True
        return super().inverse(x)
