"""Vanilla DQN: one state maps to a Q-value for every association action."""

from numbers import Integral

from torch import nn

from rl_common import QNetwork, QLearningAgent, Subcontroller


class DQN(QNetwork):
    """MLP with two ReLU hidden layers and an unbounded output per action.

    For n STAs and m APs, state_dim = n*m+n+m and action_space_size = m**n.
    Output index a uses the same association encoding as the environment.
    """

    def __init__(self, state_dim, action_space_size, hidden_dims=(64, 64)):
        super().__init__()
        widths = (state_dim, *hidden_dims, action_space_size)
        if any(isinstance(w, bool) or not isinstance(w, Integral) or w < 1 for w in widths):
            raise ValueError('DQN layer sizes must be positive integers')
        layers = []
        for index, (inputs, outputs) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Linear(inputs, outputs))
            if index < len(widths) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, state):
        return self.network(state)


class DQN_Agent(QLearningAgent):
    """Vanilla DQN with replay and a periodically synchronized target network."""
    architecture = 'DQN'

    def _make_network(self):
        return DQN(self.state_dim, self.action_space_size)

    def _all_action_values(self, network, states):
        return network(states)

    def _selected_action_values(self, states, actions):
        return self.policy_net(states).gather(1, actions[:, None]).squeeze(1)


class DQN_Subcontroller(Subcontroller):
    """RAPSOVA subcontroller using vanilla DQN."""
    architecture = 'DQN'
    agent_class = DQN_Agent
