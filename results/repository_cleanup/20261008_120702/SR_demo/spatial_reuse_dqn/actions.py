"""Optional mapping from DQN indices to application-specific actions."""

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
