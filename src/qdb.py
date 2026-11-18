"""Shared model database for Strategy 2 and raw collaboration."""

import copy

from architectures import make_q_network, normalize_architecture_mode, class_architectures


class QDBMS:
    """Store one update per (STA count, AP count).

    Updates keep the existing four-field layout for saved-data compatibility:
    [(network parameters, epsilon), training interactions, reward quality, stats].
    The interaction count records training history independently of reward quality.
    Stats are [mean, maximum, last, minimum] cumulative episode rewards.
    For AQL, network parameters include both the Q-value critic and the proposal;
    each upload/download transfers that complete pair as one model update.
    RAPSOVA selects a matching architecture independently for every class.
    """

    def __init__(self, N, M, architecture='RAPSOVA', *, zeta_small=2**5, zeta_high=3**5):
        self.N = N
        self.M = M
        self.architecture = normalize_architecture_mode(architecture)
        self.zeta_small, self.zeta_high = zeta_small, zeta_high
        self.architectures = class_architectures({
            'controller_capacity': (N, M), 'architecture': self.architecture,
            'zeta_small': zeta_small, 'zeta_high': zeta_high,
        })
        self.QDB = {}
        for n in range(2, N + 1):
            for m in range(2, M + 1):
                parameters = make_q_network(n, m, self.architectures[n, m]).get_parameters(), 1
                self.QDB[n, m] = [parameters, 0, 0, [0, 0, 900, 0]]

    def request_model(self, MDP_pair):
        return copy.deepcopy(self.QDB[MDP_pair])

    def request_value_strategy2(self, MDP_pair):
        return self.QDB[MDP_pair][2]

    def upload_strategy_2(self, MDP_pair, local_update):
        if local_update[2] >= self.QDB[MDP_pair][2]:
            self.QDB[MDP_pair] = copy.deepcopy(local_update)

    def upload_selection_without_checking(self, MDP_pair, local_update):
        """Raw collaboration: each received update replaces the global one."""
        self.QDB[MDP_pair] = copy.deepcopy(local_update)
