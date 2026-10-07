"""Per-class RTS bandits, with the paper's one-event delayed credit assignment."""
from copy import deepcopy

import numpy as np

from third_party.cosmic_octopi_bandits.ucb import RTS_ScalarizedMultiObjectiveUCB
from third_party.cosmic_octopi_bandits.kg import RTS_ScalarizedMultiObjectiveKG
from experiment_analysis.objective_space_settings import actual_threshold_sequence


def unit_directions(count, epsilon=.001):
    angles = np.clip((np.arange(count) + .5) * np.pi / (2 * count), epsilon, np.pi/2-epsilon)
    return np.column_stack((np.cos(angles), np.sin(angles)))


class ClassBandits:
    """Raw feedback is (-previous upload bytes, current learning contribution).

    Cosmic Octopi's cost-mode implementations receive the equivalent affine
    coordinates (overhead/O, 1-performance/F). O and F are fixed schedule-based
    bounds for each class, not running estimates or observed evaluation rewards.
    Each class has its own statistics, RNG, triggering counter and pending arm.
    """
    def __init__(self, algorithm, horizons, bounds, settings, *, seed=42, checkpoints=()):
        if algorithm not in ('UCB', 'KG'):
            raise ValueError('algorithm must be UCB or KG')
        self.algorithm, self.horizons = algorithm, dict(horizons)
        self.bounds = {k: np.asarray(bounds[k], float).copy() for k in horizons}
        self.arms = np.asarray(settings['arms'], float)
        if (self.arms.ndim != 1 or len(self.arms) < 2 or not np.isfinite(self.arms).all()
                or np.any(np.diff(self.arms) <= 0) or self.arms[0] != 0 or self.arms[-1] != 1):
            raise ValueError('Bandit arms must be increasing, distinct, and span [0, 1]')
        self.scaling = deepcopy(settings['threshold_scaling'])
        directions = unit_directions(settings['directions'])
        self.agents = {}
        streams = np.random.SeedSequence(seed).spawn(len(horizons))
        for (key, horizon), stream in zip(horizons.items(), streams):
            if not isinstance(horizon, int) or horizon < 0:
                raise ValueError('Class horizons must be nonnegative integers')
            if self.bounds[key].shape != (2,) or not np.all(np.isfinite(self.bounds[key]) & (self.bounds[key] > 0)):
                raise ValueError('Per-class reward scales must be finite positive pairs')
            common = dict(K=len(self.arms), D=2, weights_list=directions,
                          seed=int(stream.generate_state(1)[0]))
            if algorithm == 'UCB':
                agent = RTS_ScalarizedMultiObjectiveUCB(**common, z=np.array([-.01, -.01]),
                    observation_mode='cost', initialization='round_robin', mean_scope='scalarizer',
                    exploration_coefficient=settings['ucb_exploration'])
            else:
                initialization = settings['kg_initial_pulls'] * len(self.arms) * len(directions)
                agent = RTS_ScalarizedMultiObjectiveKG(**common, reference=np.array([-.01, -.01]),
                    horizon=max(horizon, initialization+1),
                    initial_pulls_per_pair=settings['kg_initial_pulls'],
                    exploration_coefficient=settings['kg_exploration'])
                # A rare class may end during initialization. Retain the exact
                # upstream warm-up schedule without inventing extra observations.
                agent.horizon = horizon
            self.agents[key] = agent
        self.counts = dict.fromkeys(horizons, 0)
        self.pending = dict.fromkeys(horizons, None)
        self.active_selection = dict.fromkeys(horizons, False)
        self.history, self.snapshots = [], []
        self.selection_history = []
        self.scenario_index = -1
        self.checkpoints = set(checkpoints)
        self.iteration = 0
        self.capture()

    def begin_scenario(self):
        # A fresh WLAN rollout has no causal connection to the previous rollout's
        # unfinished arm. Never assign its first reward to that discarded arm.
        self.pending = dict.fromkeys(self.pending, None)
        self.scenario_index += 1

    def recommendations(self):
        return {key: agent.recommended_arms().copy() for key, agent in self.agents.items()}

    def capture(self):
        self.snapshots.append({'iteration': self.iteration,
            'event_counts': dict(self.counts),
            'feedback_counts': {k: a.n for k, a in self.agents.items()},
            'recommended_arms': self.recommendations()})

    def select(self, key, time, performance):
        previous = self.pending[key]
        self.active_selection[key] = self.counts[key] < self.horizons[key]
        if not self.active_selection[key]:
            self.pending[key] = None
            return float(actual_threshold_sequence([1.], key, self.scaling)[0])
        if previous is not None:
            reward = np.array([-previous['overhead'], float(performance or 0.)])
            cost = -reward / self.bounds[key] + np.array([0., 1.])
            self.agents[key].update(previous['arm'], previous['direction'], cost)
            self.history.append({'class': key, 'time': float(time),
                'credited_event': self.counts[key], 'arm': previous['arm'],
                'direction': previous['direction'], 'reward': reward, 'normalized_cost': cost,
                'recommended_arms': self.agents[key].recommended_arms().copy()})
        arm, direction = self.agents[key].select_action()
        self.counts[key] += 1
        self.pending[key] = {'arm': int(arm), 'direction': int(direction), 'overhead': None,
                             'time': float(time)}
        return float(actual_threshold_sequence([self.arms[arm]], key, self.scaling)[0])

    def observe_upload(self, key, overhead):
        if self.active_selection[key]:
            self.pending[key]['overhead'] = float(overhead)
            self.iteration += 1
            self.selection_history.append({'class': key, 'scenario_index': self.scenario_index,
                'time': self.pending[key]['time'], 'event_count': self.counts[key],
                'feedback_count': self.agents[key].n, 'arm': self.pending[key]['arm'],
                'threshold': float(self.arms[self.pending[key]['arm']]),
                'recommended_arms': self.agents[key].recommended_arms().copy()})
            if self.iteration in self.checkpoints:
                self.capture()

    def finish(self):
        if self.snapshots[-1]['iteration'] != self.iteration:
            self.capture()
        return {'algorithm': self.algorithm, 'history': deepcopy(self.history),
                'selection_history': deepcopy(self.selection_history),
                'snapshots': deepcopy(self.snapshots), 'arms': self.arms.copy(),
                'event_counts': dict(self.counts),
                'feedback_counts': {k: a.n for k, a in self.agents.items()},
                'agents': deepcopy(self.agents)}


class FixedSequences:
    """Apply normalized test sequences, then use the maximum threshold."""
    def __init__(self, sequences, scaling):
        self.sequences = {k: np.asarray(v, float).copy() for k, v in sequences.items()}
        self.counts = dict.fromkeys(sequences, 0)
        self.scaling = scaling
        for value in self.sequences.values():
            if value.ndim != 1 or not np.all(np.isfinite(value) & (value >= 0) & (value <= 1)):
                raise ValueError('Test sequences must be finite and in [0, 1]')

    def begin_scenario(self):
        self.counts = dict.fromkeys(self.counts, 0)

    def select(self, key, time, performance):
        index = self.counts[key]
        self.counts[key] += 1
        values = self.sequences[key]
        value = values[index] if index < len(values) else 1.
        return float(actual_threshold_sequence([value], key, self.scaling)[0])

    def observe_upload(self, key, overhead):
        pass
