"""Paired layout-change experiment using the existing RAPSOVA agents."""

from contextlib import contextmanager
from copy import deepcopy
from numbers import Integral
import random

import numpy as np
import torch
from scipy.stats import t as student_t
from tqdm.auto import tqdm

from architectures import architecture_classes, class_architectures, make_q_network
from cluster_environment import Cluster_Environment
from toy_scenarios import fixed_mobile_cluster


class RecordedDemandCluster(Cluster_Environment):
    """Shared reward/state formulas with one recorded demand vector per instant.

    This experiment holds demand fixed within an instant, including the state
    and reward calls. It does not change the normal simulator's sampling rules.
    """

    def __init__(self, environment, decision_times, required_rates):
        self.__dict__.update(deepcopy(environment.__dict__))
        self.decision_times = np.asarray(decision_times, dtype=float).copy()
        self.required_rates = np.asarray(required_rates, dtype=float).copy()
        if (self.required_rates.shape != (len(self.decision_times), self.num_stas)
                or not np.isfinite(self.required_rates).all()
                or np.any(self.required_rates < 0)):
            raise ValueError('A finite nonnegative demand vector is required per decision instant')

    def _get_state(self, t, *, required_rates=None):
        if required_rates is None:
            i = int(np.searchsorted(self.decision_times, t))
            if i == len(self.decision_times) or self.decision_times[i] != t:
                raise ValueError('Training must use the recorded decision instants')
            required_rates = self.required_rates[i]
        return super()._get_state(t, required_rates=required_rates)


@contextmanager
def _seeded(seed):
    """Isolate experiment RNGs from the rest of the notebook, also on errors."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def two_visit_performance(first_rewards, second_rewards):
    """Paper Eq. 31 for two successive visits, one subcontroller per visit.

    This is f_2 (higher is better), not a reward variance or a new definition of
    instability. Bounds are computed separately for each comparison branch.
    """
    first, second = (np.asarray(r, dtype=float) for r in (first_rewards, second_rewards))
    if any(r.ndim != 1 or not len(r) or not np.isfinite(r).all() for r in (first, second)):
        raise ValueError('Both visits must contain finite completed episode rewards')
    lower = float(first.min())
    upper = max(0., float(first.max()), float(second.max()))
    eligible = lower < upper
    scores = np.exp((second - upper) / (upper - lower)) if eligible else np.zeros_like(second)
    return {'learning_performance': float(scores.mean()),
            'episode_scores': scores, 'lower_bound': lower, 'upper_bound': upper,
            'eligible': eligible}


def parameter_transfer_audit(result):
    """Compare the stored initial weights against A's final checkpoint.

    New experiment results capture the agent's actually loaded weights. Older
    results stored the supplied initialization; those can still be compared.
    Exact equality is expected for transfer and inequality for random restart.
    Storage sharing is checked separately from equality of tensor values.
    """
    source = result['source']['final_parameters']
    rows = []
    for name in ('transfer', 'restart'):
        candidate = result[name]['initial_parameters']
        if source.keys() != candidate.keys():
            raise ValueError('Checkpoint parameter keys do not match')
        equal, shared, maximum = True, False, 0.
        source_storage = {(x.device, x.untyped_storage().data_ptr())
                          for x in source.values() if x.numel()}
        for key, original in source.items():
            value = candidate[key]
            if original.shape != value.shape:
                raise ValueError(f'Parameter shape mismatch for {key}')
            equal = equal and torch.equal(original.cpu(), value.cpu())
            if value.numel():
                maximum = max(maximum, float((original.cpu().double() - value.cpu().double()).abs().max()))
                shared = shared or (value.device, value.untyped_storage().data_ptr()) in source_storage
        rows.append({'branch': name, 'equals_source_final': bool(equal),
                     'shares_source_storage': bool(shared), 'max_absolute_difference': maximum,
                     'starting_epsilon': result[name]['initial_epsilon']})
    return rows


def mean_confidence_interval(samples, confidence=.90):
    """Pointwise Student-t interval for the mean across independent runs.

    Axis zero is runs, never episodes or transitions. For a paired comparison,
    supply each run's transfer-minus-restart difference before summarizing.
    These are confidence intervals for means, not prediction or simultaneous
    confidence bands. No clipping to physical bounds is performed.
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim < 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Confidence intervals require at least two finite runs')
    if isinstance(confidence, bool) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('confidence must lie strictly between zero and one')
    count = len(values)
    mean = values.mean(axis=0)
    sem = values.std(axis=0, ddof=1) / np.sqrt(count)
    half_width = student_t.ppf((1 + confidence) / 2, df=count - 1) * sem
    return {'mean': mean, 'lower': mean - half_width, 'upper': mean + half_width,
            'sem': sem, 'n_runs': count, 'confidence': confidence}


def run_layout_transfer_repetitions(params, target_class=(5, 3), *, n_runs=20,
                                    base_seed=42, progress=True, training_progress=False,
                                    keep_layouts=False, **experiment_options):
    """Repeat the paired experiment with disjoint seed blocks across runs.

    Run k uses base_seed + 6*k through base_seed + 6*k + 5 for the six RNG
    roles in run_layout_transfer_experiment. Each run freshly generates both
    layouts and all model initializations. Transfer and restart are paired only
    within a run. The full experiment is performed only when this is called.
    Preserve raw rewards and parameter snapshots; omit bulky layout objects by
    default. Keep them by setting keep_layouts=True when trajectory audits matter.
    """
    if isinstance(n_runs, bool) or not isinstance(n_runs, Integral) or n_runs < 2:
        raise ValueError('n_runs must be an integer >= 2 for confidence intervals')
    if (isinstance(base_seed, bool) or not isinstance(base_seed, Integral)
            or base_seed < 0 or base_seed + 6 * (n_runs - 1) >= 2**32 - 6):
        raise ValueError('The complete seed range must fit in [0, 2**32 - 6)')
    if 'seed' in experiment_options:
        raise ValueError('Use base_seed to configure repetition seeds')
    runs = []
    with tqdm(total=n_runs, desc='Independent paired runs', unit='run',
              disable=not progress, dynamic_ncols=True) as bar:
        for i in range(n_runs):
            seed = int(base_seed + 6 * i)
            bar.set_postfix(run=i + 1, seed=seed, refresh=False)
            result = run_layout_transfer_experiment(
                deepcopy(params), target_class=target_class, seed=seed,
                progress=training_progress, **experiment_options)
            if not keep_layouts:
                result.pop('layout_a', None)
                result.pop('layout_b', None)
            runs.append(result)
            bar.update(1)
    return runs


def run_layout_transfer_experiment(params, target_class=(5, 3), *, episodes=10,
                                   steps_per_episode=100, seed=42, device='cpu',
                                   branch_epsilon=None, agent_options=None, progress=True):
    """Train A once; compare warm and random initialization on identical B.

    Only learned network parameters transfer (including the proposal for AQL).
    Both B agents have fresh optimizers, empty replay, synchronized targets, and
    the SAME starting epsilon: A's final epsilon unless explicitly overridden.
    Each B branch uses the same training RNG seed. The mobility and demand traces
    are generated before learning, so they cannot depend on policy actions.
    AP channel assignments are retained across layouts; only geometry/mobility
    realizations and demand traces change. All devices stay active. No SR agent
    or QDB upload is involved in this isolated initialization experiment.

    Returns rewards, parameter snapshots, physical layouts and traces. Does not
    mutate params, touch training caches, or change the caller's RNG states.
    """
    use_ns3 = params.get('radio_backend', 'python') == 'ns3'
    if use_ns3:
        from ns3_backend.client import check_runtime
        check_runtime(params)  # Before generating either mobile layout.
    for name, value in [('episodes', episodes), ('steps_per_episode', steps_per_episode)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32 - 6:
        raise ValueError('seed must be an integer in [0, 2**32 - 6)')
    if branch_epsilon is not None and (isinstance(branch_epsilon, bool)
            or not np.isfinite(branch_epsilon) or not 0 <= branch_epsilon <= 1):
        raise ValueError('branch_epsilon must lie in [0, 1] or be None')
    pair = tuple(target_class)
    architecture = class_architectures(params)[pair]
    _, agent_class, _ = architecture_classes(architecture)
    options = deepcopy(agent_options or {})
    reserved = {'env', 'initial_parameters', 'epsilon_start', 'device'} & options.keys()
    if reserved:
        raise ValueError(f'Use the explicit experiment controls for {sorted(reserved)}')
    options['device'] = device
    steps = episodes * steps_per_episode

    def make_layout(layout_seed):
        with _seeded(layout_seed):
            env, times = fixed_mobile_cluster(
                params, steps, num_stas=pair[0], num_aps=pair[1], beta=params['beta'])
        rng = np.random.default_rng(layout_seed)
        demands = np.column_stack([rng.choice(sta.data_rates, len(times)) for sta in env.stas])
        if use_ns3:
            from ns3_backend.scenario import environment_scenario, demands_at
            replay = environment_scenario(env, params, layout_seed)
            env.ns3_demand_history = replay['ns3_demand_history']
            demands = np.stack([demands_at(replay, [s.sta_id for s in env.stas], t) for t in times])
        return RecordedDemandCluster(env, times, demands), times

    layout_a, times_a = make_layout(seed)
    layout_b, times_b = make_layout(seed + 1)
    # The intervention is a change of layout, not a change of radio channels.
    for ap_a, ap_b in zip(layout_a.aps, layout_b.aps):
        ap_b.central_freq = ap_a.central_freq

    def initial_parameters(initial_seed):
        with _seeded(initial_seed):
            return deepcopy(make_q_network(*pair, architecture).get_parameters())

    def train(label, layout, times, parameters, epsilon, train_seed):
        if progress:
            print(label)
        with _seeded(train_seed):
            if use_ns3:
                from ns3_backend.environment import train_fixed_agent
                return train_fixed_agent(agent_class, layout, params, parameters, epsilon,
                                         episodes, steps_per_episode, times, seed=train_seed,
                                         options=options, progress=progress)
            agent = agent_class(env=deepcopy(layout), initial_parameters=deepcopy(parameters),
                                epsilon_start=epsilon, **options)
            loaded_parameters = deepcopy(agent.get_parameters())
            rewards = agent.train(episodes, max_steps=steps_per_episode,
                                  decision_times=times, verbose=False, progress=progress)
            return {'episode_rewards': np.asarray(rewards, dtype=float),
                    'initial_parameters': loaded_parameters,
                    'final_parameters': deepcopy(agent.get_parameters()),
                    'initial_epsilon': epsilon, 'final_epsilon': float(agent.epsilon)}

    first = train('Layout A: initial training', layout_a, times_a,
                  initial_parameters(seed + 2), 1., seed + 3)
    epsilon = first['final_epsilon'] if branch_epsilon is None else float(branch_epsilon)
    transfer = train('Layout B: transferred parameters', layout_b, times_b,
                     first['final_parameters'], epsilon, seed + 5)
    restart = train('Layout B: random parameters', layout_b, times_b,
                    initial_parameters(seed + 4), epsilon, seed + 5)
    for branch in (transfer, restart):
        branch.update(two_visit_performance(first['episode_rewards'], branch['episode_rewards']))
    return {'architecture': architecture, 'target_class': pair, 'seed': seed,
            'episodes': episodes, 'steps_per_episode': steps_per_episode,
            'simulation_params': deepcopy(params), 'agent_options': deepcopy(options),
            'layout_a': layout_a, 'layout_b': layout_b,
            'decision_times_a': times_a, 'decision_times_b': times_b,
            'source': first, 'transfer': transfer, 'restart': restart}
