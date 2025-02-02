"""Multilayer perceptron used as conditioner network inside flows."""

from itertools import pairwise

from torch import nn


class MLP(nn.Sequential):
    """Multilayer perceptron."""

    def __init__(self, *layer_sizes: int, leaky_a: float = 0.2) -> None:
        """Stack linear layers with leaky ReLUs in between (none after the last)."""
        layers = []
        for s1, s2 in pairwise(layer_sizes):
            layers.append(nn.Linear(s1, s2))
            layers.append(nn.LeakyReLU(leaky_a))
        super().__init__(*layers[:-1])  # drop last ReLU
