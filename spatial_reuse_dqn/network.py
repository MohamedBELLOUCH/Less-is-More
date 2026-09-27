"""Feed-forward Q approximator with ReLU hidden layers and linear Q outputs."""

from torch import Tensor, nn

from .config import DQNConfig


def _linear_relu_layers(input_size, hidden_sizes, output_size):
    """Shared initialization and hidden layers for vector/scalar Q networks."""
    layers: list[nn.Module] = []
    sizes = (input_size, *hidden_sizes, output_size)
    for index, (before, after) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(before, after)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if index < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Default architecture: 100 -> 40 -> 40 -> 36.

    Linear outputs allow negative Q-values. The paper only says 'ReLU'; using
    it for hidden layers is the conventional DQN interpretation. Initialization
    is Xavier uniform with zero biases, made explicit rather than framework-bound.
    """

    def __init__(self, config: DQNConfig) -> None:
        super().__init__()
        self.layers = _linear_relu_layers(config.observation_dim, config.hidden_sizes,
                                          config.action_count)

    def forward(self, observations: Tensor) -> Tensor:
        return self.layers(observations)
