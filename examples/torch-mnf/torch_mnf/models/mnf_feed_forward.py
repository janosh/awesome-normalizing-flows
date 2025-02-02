"""Feed-forward network built from MNF linear layers."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

from torch.nn import BatchNorm1d, ReLU, Sequential

import torch_mnf.layers


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Unpack

    import torch
    from torch import nn

    from torch_mnf.layers.mnf_linear import MNFFlowKwargs


class MNFFeedForward(Sequential):
    """Feed-forward neural network with parameter posteriors modeled by NFs."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: type[nn.Module] = ReLU,
        **kwargs: Unpack[MNFFlowKwargs],
    ) -> None:
        """Initialize the model."""
        layers = []
        for s1, s2 in pairwise(layer_sizes):
            layers.extend(
                [
                    torch_mnf.layers.MNFLinear(s1, s2, **kwargs),
                    activation(),
                    BatchNorm1d(s2),
                ]
            )
        super().__init__(*layers[:-2])  # drop final activation and batch norm

    def kl_div(self) -> torch.Tensor:
        """Compute current KL divergence of the whole model.

        Should be included as a regularization term in the loss function. Tensorflow
        will issue warnings "Gradients do not exist for variables of MNFLinear" if you
        forget.
        """
        return sum(lyr.kl_div() for lyr in self if hasattr(lyr, "kl_div"))
