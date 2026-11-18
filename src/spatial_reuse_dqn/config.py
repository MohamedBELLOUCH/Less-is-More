"""Paper hyperparameters and explicitly configurable implementation choices."""

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class DQNConfig:
    """CCA-only settings from Huang & Chin (2022), Tables II and IV.

    The paper reports an epsilon decay factor but no formula. This implementation
    uses max(epsilon_min, epsilon_start * exp(-epsilon_decay * completed_steps)).
    For InstL a completed step is one accepted transition. For EpL it is one
    completed device sweep (episode), including replay warm-up in both cases.
    Target updates are counted in actual optimizer steps instead.

    architecture='DQA' replaces the vector-output network with scalar Q(s, a).
    action_values specifies the ordered physical CCA choices in dBm; the toy
    adapter supplies its actual grid. Standalone agents without action_values
    use evenly spaced choices in [-82, -10] (a single action uses -82).
    """

    observation_dim: int = 100
    action_count: int = 36
    hidden_sizes: tuple[int, ...] = (40, 40)
    learning_rate: float = 0.001
    discount_factor: float = 0.95
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.004
    epsilon_min: float = 0.001
    batch_size: int = 32
    replay_capacity: int = 200
    target_update_interval: int = 100
    seed: int = 0
    architecture: str = 'DQN'
    action_values: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        for name in (
            "observation_dim", "action_count", "batch_size",
            "replay_capacity", "target_update_interval",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.hidden_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 1
            for size in self.hidden_sizes
        ):
            raise ValueError("hidden_sizes must contain positive integers")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size cannot exceed replay_capacity")
        for name in (
            "learning_rate", "discount_factor", "epsilon_start",
            "epsilon_decay", "epsilon_min",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.discount_factor <= 1:
            raise ValueError("discount_factor must be between 0 and 1")
        if not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError("require 0 <= epsilon_min <= epsilon_start <= 1")
        if self.epsilon_decay < 0:
            raise ValueError("epsilon_decay cannot be negative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        if self.architecture not in ('DQN', 'DQA'):
            raise ValueError("architecture must be 'DQN' or 'DQA'")
        if self.action_values is not None:
            try:
                values = tuple(self.action_values)
            except TypeError as error:
                raise ValueError('action_values must contain one finite CCA value per action') from error
            if (len(values) != self.action_count
                    or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                           for v in values)):
                raise ValueError('action_values must contain one finite CCA value per action')
            values = tuple(float(v) for v in values)
            if len(set(values)) != len(values):
                raise ValueError('action_values must be distinct')
            object.__setattr__(self, 'action_values', values)
