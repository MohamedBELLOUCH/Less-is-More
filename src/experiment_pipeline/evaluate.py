"""Evaluate frozen policies and measure network throughput and fairness."""
from ._dispatch import dispatch


_PROTOCOLS = {
    'single_class': (__name__, 'evaluate_threshold_experiment'),
    'coexistence': ('experiment_analysis.coexistence', 'evaluate_arm'),
    'single_class_tail': ('experiment_analysis.coexistence_evaluation', 'evaluate_single_class_tail'),
    'coexistence_tail': ('experiment_analysis.coexistence_evaluation', 'evaluate_scenario_tail'),
    'multiclass': ('experiment_analysis.multiclass_evaluation', 'evaluate_network'),
    'multiclass_tail': ('experiment_analysis.coexistence_evaluation', 'evaluate_multiclass_tail'),
    'network': ('network_evaluation', 'evaluate_network_policies'),
    'max_rssi': ('fixed_cluster', 'evaluate_max_rssi'),
    'packet_policy': ('ns3_backend.experiment', 'evaluate_policy'),
    'delivered_throughput': ('experiment_analysis.delivered_throughput', 'replay_delivered_throughput'),
}


def Evaluate(result, *args, protocol='single_class', **options):
    """Measure committed models without training, replay insertion, or uploads.

    The default takes (training_result, evaluation_environment). Coupled and
    multiclass protocols additionally take evaluation parameters. Baseline and
    packet-policy protocols take the environment first. Existing analytical and
    delivered-throughput outputs and evaluation windows are retained separately.
    """
    return dispatch('Evaluate', _PROTOCOLS, protocol, result, *args, **options)


def evaluate_threshold_experiment(result, environment, *, duration=10., seed=1042,
                                  progress=True, name='RAPSOVA'):
    """Evaluate the committed target-class QDB on a copy of the supplied layout."""
    import copy
    import random
    import numpy as np
    import torch
    from fixed_cluster import _evaluate_policy
    from network_evaluation import _frozen_agent
    from response_timing import regular_grid_times

    pair = (environment.num_stas, environment.num_aps)
    if pair != tuple(result['target_class']):
        raise ValueError('Evaluation network must match the trained target MDP class')
    params = getattr(environment, 'experiment_params', {})
    if params.get('radio_backend') == 'ns3':
        from ns3_backend.experiment import evaluate_policy
        return evaluate_policy(environment, params, qdb=result['qdb'], duration=duration,
                               seed=seed, progress=progress, name=name)
    qdb = result['qdb']
    if getattr(qdb, 'approximate_rewards', True):
        raise ValueError('Evaluation requires a QDB from true training')
    if not np.isfinite(duration) or duration <= 0 or duration > environment.scenario_duration:
        raise ValueError('Evaluation duration must fit the generated small network')
    env = copy.deepcopy(environment)
    times = np.asarray(regular_grid_times(0., duration, env.time_step))
    responses = np.asarray(regular_grid_times(0., duration, env.response_time))
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            # Load only the committed model for this class; freeze all parameters.
            agent = _frozen_agent(env, pair, qdb)
            def select_action(state, t):
                if agent.architecture == 'AQL':
                    return int(agent._search(agent._state_tensor(state))[0].item())
                return agent.select_action(state, exploration=False)
            measured = _evaluate_policy(
                env, times, select_action, seed=seed + 1, device=agent.device,
                end_time=duration, name=name, progress=progress, response_times=responses)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    measured['radio_backend'] = 'python'
    measured['evaluation_backend'] = 'python'
    measured['training_backend'] = result.get('simulation_parameters', {}).get(
        'radio_backend', getattr(qdb, 'radio_backend', 'python'))
    return measured
