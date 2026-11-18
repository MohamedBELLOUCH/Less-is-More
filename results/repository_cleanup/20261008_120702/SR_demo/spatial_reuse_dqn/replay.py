"""Finite FIFO replay with uniform sampling and agent-local randomness."""

from collections import deque
import math
from numbers import Integral, Real
import random

import numpy as np

from .experience import Transition, observation_array


class ReplayBuffer:
    """Owns validated transitions; callers may reuse their measurement arrays."""

    def __init__(
        self, capacity: int, observation_dim: int, action_count: int, *, seed: int = 0
    ) -> None:
        for name, value in (
            ("capacity", capacity), ("observation_dim", observation_dim),
            ("action_count", action_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.capacity = capacity
        self.observation_dim = observation_dim
        self.action_count = action_count
        self._items: deque[Transition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def append(self, transition: Transition) -> None:
        """Reject invalid data before changing the buffer."""
        if not isinstance(transition, Transition):
            raise TypeError("expected a Transition")
        action = transition.action
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("action must be an integer index")
        if not 0 <= action < self.action_count:
            raise ValueError(f"action must be in [0, {self.action_count})")
        reward = transition.reward
        if isinstance(reward, (bool, np.bool_)) or not isinstance(reward, Real):
            raise ValueError("reward must be a finite real number")
        if not math.isfinite(reward) or abs(reward) > np.finfo(np.float32).max:
            raise ValueError("reward must be finite and representable in float32")
        if not isinstance(transition.terminated, (bool, np.bool_)):
            raise ValueError("terminated must be a boolean")
        state = observation_array(transition.state, self.observation_dim)
        next_state = observation_array(transition.next_state, self.observation_dim)
        state.setflags(write=False)
        next_state.setflags(write=False)
        self._items.append(Transition(
            state, int(action), float(reward), next_state, bool(transition.terminated)
        ))

    def sample(self, batch_size: int) -> list[Transition]:
        """Uniform sample without replacement; observations are returned as copies."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be an integer")
        if not 1 <= batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and the current replay size")
        return [
            Transition(t.state.copy(), t.action, t.reward, t.next_state.copy(), t.terminated)
            for t in self._rng.sample(list(self._items), batch_size)
        ]

    def state_dict(self) -> dict:
        """Only Python primitives, suitable for a weights_only checkpoint."""
        return {
            "items": [
                {
                    "state": t.state.tolist(), "action": t.action, "reward": t.reward,
                    "next_state": t.next_state.tolist(), "terminated": t.terminated,
                }
                for t in self._items
            ],
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Validate a replacement buffer before adopting its contents."""
        if len(state["items"]) > self.capacity:
            raise ValueError("checkpoint replay exceeds configured capacity")
        replacement = ReplayBuffer(self.capacity, self.observation_dim, self.action_count)
        for item in state["items"]:
            replacement.append(Transition(**item))
        replacement._rng.setstate(state["rng_state"])
        self._items = replacement._items
        self._rng = replacement._rng
