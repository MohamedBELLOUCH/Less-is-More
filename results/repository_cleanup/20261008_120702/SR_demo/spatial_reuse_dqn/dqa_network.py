"""Scalar state-action Q approximator for the isolated spatial-reuse toy."""

import torch
from torch import Tensor, nn

from .config import DQNConfig
from .network import _linear_relu_layers


class StateActionQNetwork(nn.Module):
    """Q(s, a): concatenate an interference history and one encoded CCA value.

    observations has shape (batch, observation_dim); actions has shape (batch, 1)
    and contains (CCA_dBm + 82) / 72, not an action index. The output is (batch, 1).
    Hidden widths, ReLU activations and Xavier initialization match the DQN option.
    The final linear unit allows either sign. The adapter supplies physical action
    values so irregular or reordered threshold grids retain their true meaning.
    """

    def __init__(self, config: DQNConfig) -> None:
        super().__init__()
        self.layers = _linear_relu_layers(config.observation_dim + 1, config.hidden_sizes, 1)

    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        return self.layers(torch.cat((observations, actions), dim=1))
