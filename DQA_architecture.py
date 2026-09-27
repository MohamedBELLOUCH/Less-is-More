"""Deep Q-value Approximator: a state and an action map to one Q-value."""

import numpy as np
import torch
from torch import nn

from rl_common import QNetwork, QLearningAgent, Subcontroller
from utils import matrix_representation

class DQA(QNetwork):
    """
    Neural network for Q-value approximation of state-action pairs.
    """
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, state_dim + action_dim),
            nn.Linear(state_dim + action_dim, 1)  # Single Q-value for state-action pair
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)  # Concatenate state and action
        return self.network(x)
    

class DQA_Agent(QLearningAgent):
    """Learn scalar Q(state, action) with batched enumeration of actions."""
    architecture = 'DQA'

    def _make_network(self):
        return DQA(self.state_dim, self.action_dim)

    def action_representation(self, action_ind):
        """
        Convert action index to binary matrix using environment's function.
        """
        # Assuming env.matrix_representation returns a numpy array of shape (num_stas, num_aps)
        matrix = matrix_representation(action_ind, self.env.num_stas, self.env.num_aps)
        return matrix.flatten().astype(np.float32)

    def _action_encodings(self):
        # Older pickled agents have no cached action matrices.
        if not hasattr(self, '_action_matrices'):
            self._action_matrices = torch.from_numpy(np.stack([
                self.action_representation(i) for i in range(self.action_space_size)
            ])).to(self.device)
        elif self._action_matrices.device != self.device:
            # Also migrate CPU caches restored from older agent pickles.
            self._action_matrices = self._action_matrices.to(self.device)
        return self._action_matrices

    def _all_action_values(self, network, states):
        """Evaluate all associations in one batch; preserve first-index tie breaking."""
        batch = len(states)
        states = states[:, None, :].expand(-1, self.action_space_size, -1)
        actions = self._action_encodings()[None, :, :].expand(batch, -1, -1)
        return network(states.reshape(-1, self.state_dim),
                       actions.reshape(-1, self.action_dim)).reshape(batch, self.action_space_size)

    def _selected_action_values(self, states, actions):
        return self.policy_net(states, self._action_encodings()[actions]).squeeze(1)


class DQA_Subcontroller(Subcontroller):
    """RAPSOVA subcontroller using the DQA agent."""
    architecture = 'DQA'
    agent_class = DQA_Agent
