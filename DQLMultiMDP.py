"""Legacy import names for old notebooks and serialized DQA scenarios.

New code uses DQA_architecture; the vanilla DQN lives in DQN_architecture.
No model or training implementation is kept in this compatibility module.
"""

from DQA_architecture import DQA as DQN, DQA_Agent as DQNAgent, DQA_Subcontroller as DQL_MultiMDP_Agent
from rl_common import ReplayBuffer

__all__ = ['DQN', 'DQNAgent', 'DQL_MultiMDP_Agent', 'ReplayBuffer']
