"""Paper bandit policies: delayed credit and finite per-class threshold horizons."""
from copy import deepcopy

import numpy as np

from experiment_analysis.model_based import unit_directions
from experiment_analysis.objective_space_settings import actual_threshold_sequence
from model_calibration.threshold_space import pareto_mask_minimize
from .bandits import ClassBandits


class ParetoUCB:
    """Empirical Pareto UCB1, Drugan & Nowe (2013), Section IV.

    Unknown Pareto-set size is bounded by K. The cost-space lower confidence
    vectors are equivalent to the paper's reward-space upper confidence vectors.
    Source: https://ai.vub.ac.be/sites/default/files/MO_MAB_IJCNN_Accepted_v2.pdf
    """
    def __init__(self, arms, seed):
        self.K, self.D, self.n = arms, 2, 0
        self.counts = np.zeros(arms, int)
        self.means = np.zeros((arms, 2))
        self.rng = np.random.default_rng(seed)

    def select_action(self):
        unseen = np.flatnonzero(self.counts == 0)
        if len(unseen):
            return int(unseen[0]), 0
        bonus = np.sqrt(2 * np.log(max(self.n, 1) * (self.D * self.K)**.25) / self.counts)
        front = np.flatnonzero(pareto_mask_minimize(self.means - bonus[:, None]))
        return int(self.rng.choice(front)), 0

    def update(self, arm, direction, costs):
        self.counts[arm] += 1
        self.means[arm] += (costs - self.means[arm]) / self.counts[arm]
        self.n += 1

    def recommended_arms(self):
        seen = np.flatnonzero(self.counts)
        return seen[pareto_mask_minimize(self.means[seen])] if len(seen) else seen


class PaperBandits(ClassBandits):
    """Independent outer runs; repeated phases retain learned bandit statistics.

    Fixed payload bounds scale bytes for bandit decisions only. Learning scores
    retain their unit scale. An adaptive ideal point keeps positive-exponent
    scores visible to cost scalarization instead of clipping them to zero.
    """
    def __init__(self, algorithm, horizons, bounds, settings, *, seed, phases=1):
        super().__init__('KG' if algorithm == 'Scalarized KG' else 'UCB',
                         horizons, bounds, settings, seed=seed)
        self.algorithm = algorithm
        directions = unit_directions(settings['directions'])
        streams = np.random.SeedSequence(seed).spawn(len(horizons))
        for (key, agent), stream in zip(list(self.agents.items()), streams):
            if algorithm == 'Pareto UCB':
                self.agents[key] = ParetoUCB(len(self.arms), int(stream.generate_state(1)[0]))
            elif algorithm == 'Scalarized UCB':
                agent.weights_list = [row.copy() for row in directions]
            elif algorithm == 'Scalarized KG':
                agent.weights = directions.copy()
                agent.horizon = horizons[key] * phases
            else:
                raise ValueError('Unknown paper bandit algorithm')
        self.latest_time = {}
        self.total_counts = dict.fromkeys(horizons, 0)

    def begin_scenario(self):
        super().begin_scenario()
        self.counts = dict.fromkeys(self.horizons, 0)
        self.active_selection = dict.fromkeys(self.horizons, False)

    def _update(self, key, previous, performance):
        reward = np.array([-previous['overhead'], float(performance)])
        cost = -reward / self.bounds[key]
        if not np.isfinite(cost).all():
            raise FloatingPointError(f'Nonfinite bandit feedback for {key}')
        agent = self.agents[key]
        if self.algorithm == 'Scalarized UCB':
            agent.z = np.minimum(agent.z, cost - .01)
            for j, sub in enumerate(agent.scalar_ucbs):
                for arm in np.flatnonzero(sub['nji']):
                    sub['mean_scalar'][arm] = agent.scalar_score(sub['mean_vec'][arm], j)
        elif self.algorithm == 'Scalarized KG':
            agent.reference = np.minimum(agent.reference, cost - .01)
        agent.update(previous['arm'], previous['direction'], cost)
        self.history.append(dict(mdp_class=key, time=self.latest_time[key],
            arm=previous['arm'], reward=reward, normalized_cost=cost))

    def select(self, key, time, performance):
        self.latest_time[key] = float(time)
        previous = self.pending[key]
        # Credit the J-th arm if its response arrives at event J+1, then exhaust.
        if previous is not None:
            self._update(key, previous, performance)
            self.pending[key] = None
        self.active_selection[key] = self.counts[key] < self.horizons[key]
        if not self.active_selection[key]:
            return float(actual_threshold_sequence([1.], key, self.scaling)[0])
        arm, direction = self.agents[key].select_action()
        self.counts[key] += 1
        self.total_counts[key] += 1
        self.pending[key] = dict(arm=int(arm), direction=int(direction), overhead=None, time=float(time))
        return float(actual_threshold_sequence([self.arms[arm]], key, self.scaling)[0])

    def observe_upload(self, key, overhead):
        selected = self.active_selection[key]
        if selected:
            self.pending[key]['overhead'] = float(overhead)
        self.iteration += 1
        self.selection_history.append(dict(
            **{'class': key}, scenario_index=self.scenario_index, time=self.latest_time[key],
            event_count=self.total_counts[key], feedback_count=self.agents[key].n,
            arm=self.pending[key]['arm'] if selected else None,
            recommended_arms=self.agents[key].recommended_arms().copy()))

    def finish(self):
        return dict(algorithm=self.algorithm, history=deepcopy(self.history),
            selection_history=deepcopy(self.selection_history), arms=self.arms.copy(),
            event_counts=dict(self.total_counts), feedback_counts={k: a.n for k, a in self.agents.items()})
