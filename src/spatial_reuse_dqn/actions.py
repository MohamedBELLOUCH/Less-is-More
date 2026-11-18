"""Optional mapping from DQN indices to application-specific actions."""

import numpy as np

from numbers import Integral
from typing import Generic, Iterable, TypeVar

Action = TypeVar("Action")


class DiscreteActionSpace(Generic[Action]):
    """An explicitly supplied, ordered action table.

    For CCA control pass thresholds in dBm. The paper supplies 36 actions and
    bounds but not their exact enumeration, so no threshold grid is invented.
    This table belongs to the adapter and must be persisted with its deployment.
    """

    def __init__(self, values: Iterable[Action]) -> None:
        self._values = tuple(values)
        if not self._values:
            raise ValueError("action space cannot be empty")

    def __len__(self) -> int:
        return len(self._values)

    @property
    def values(self) -> tuple[Action, ...]:
        return self._values

    def decode(self, index: int) -> Action:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError("action index must be an integer")
        if not 0 <= index < len(self):
            raise ValueError("action index is out of bounds")
        return self._values[index]


DEFAULT_CCA_THRESHOLDS_DBM = (-82., -72., -62., -52., -42.)

def cca_action_space(values):
    thresholds = np.asarray(values, dtype=float)
    if (thresholds.ndim != 1 or not len(thresholds)
            or not np.isfinite(thresholds).all()
            or np.any(thresholds > -10)
            or len(np.unique(thresholds)) != len(thresholds)):
        raise ValueError('CCA choices must be distinct finite thresholds no greater than -10 dBm')
    return DiscreteActionSpace(thresholds.tolist())
