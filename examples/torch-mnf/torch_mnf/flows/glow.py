"""Glow's invertible 1x1 convolution as an LU-decomposed linear flow."""

import torch
from torch import nn


class Glow(nn.Module):
    """Glow: Generative Flow with Invertible 1x1 Convolutions.

    Kingma and Dhariwal, Jul 2018, https://arxiv.org/abs/1807.03039.
    """

    def __init__(self, dim: int) -> None:
        """Initialize W = P L (U + diag(S)) from a random orthogonal matrix."""
        super().__init__()
        Q = torch.nn.init.orthogonal_(torch.randn(dim, dim))
        P, L, U = torch.linalg.lu(Q)
        self.P = P  # remains fixed during optimization
        self.L = nn.Parameter(L)  # lower triangular portion
        self.S = nn.Parameter(U.diag())  # "crop out" the diagonal to its own parameter
        # "crop out" diagonal, stored in S
        self.U = nn.Parameter(torch.triu(U, diagonal=1))

    def _assemble_W(self) -> torch.Tensor:
        """Assemble W from its pieces (P, L, U, S)."""
        L = torch.tril(self.L, diagonal=-1) + torch.eye(len(self.L))
        U = torch.triu(self.U, diagonal=1)
        return self.P @ L @ (U + self.S.diag())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map z -> x and return the log abs det of the Jacobian."""
        W = self._assemble_W()
        x = z @ W
        log_det = self.S.abs().log().sum()
        return x, log_det

    def inverse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map x -> z and return the log abs det of the inverse Jacobian."""
        W = self._assemble_W()
        W_inv = torch.inverse(W)
        z = x @ W_inv
        log_det = -self.S.abs().log().sum()
        return z, log_det
