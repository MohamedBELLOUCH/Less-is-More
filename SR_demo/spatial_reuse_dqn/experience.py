"""Typed, transport-independent observations, experiences and training metrics."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


Observation = Sequence[float] | NDArray[np.floating]


def observation_array(value: Observation, size: int) -> NDArray[np.float32]:
    """Validate a single observation and take an owned float32 copy.

    No unit conversion, padding, feature augmentation or normalization is hidden
    here. Supply one complete history in a consistent representation.
    """
    try:
        if np.iscomplexobj(value):
            raise ValueError("complex observations are not supported")
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(value, dtype=np.float32, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("observation must contain real numeric values") from error
    if result.shape != (size,):
        raise ValueError(f"observation must have shape ({size},), got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("observation must be finite after float32 conversion")
    return result


@dataclass(frozen=True)
class Transition:
    """One completed decision for one device.

    Both observations must belong to the SAME device. A device sweep ending is
    not an MDP termination. Set terminated only when no future return exists.
    The agent copies state arrays when accepting a transition into replay.
    """

    state: Observation
    action: int
    reward: float
    next_state: Observation
    terminated: bool = False


@dataclass(frozen=True)
class TrainingResult:
    """Metrics after accepting a transition; loss=None during replay warm-up."""

    loss: float | None
    epsilon: float
    transition_count: int
    update_count: int
    target_synced: bool
