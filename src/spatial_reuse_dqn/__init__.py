"""Instant Q-learning with DQN or DQA networks, independent of simulators."""

from .actions import DiscreteActionSpace
from .agent import InstantDQNAgent
from .config import DQNConfig
from .dqa_network import StateActionQNetwork
from .experience import Observation, TrainingResult, Transition
from .network import QNetwork
from .replay import ReplayBuffer

__all__ = [
    "DQNConfig", "DiscreteActionSpace", "InstantDQNAgent", "Observation",
    "QNetwork", "StateActionQNetwork", "ReplayBuffer", "TrainingResult", "Transition",
]

# Pickles made before the source cleanup can still resolve the former module.
import sys as _sys
from . import slot_environment as _slot_environment
_sys.modules.setdefault(__name__ + '.toy_environment', _slot_environment)
