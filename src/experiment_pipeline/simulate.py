"""Train policies and measure upload/learning histories on generated scenarios."""
from ._dispatch import dispatch


_PROTOCOLS = {
    'online_policy': ('model_free.paper_environment', 'simulate_policy'),
    'single_class': ('experiment_analysis.single_class', 'simulate_single_mdp_class'),
    'single_class_cached': (__name__, 'run_threshold_experiment'),
    'coexistence': ('experiment_analysis.coexistence', 'run_arm'),
    'multiclass': ('experiment_analysis.multiclass', 'run_configuration'),
    'multiclass_sequences': ('experiment_analysis.sequence_experiment', 'run_sequence_configuration'),
    'rapsova_diagnostic': ('model_calibration.diagnostic', 'run_real_training'),
    'sr_diagnostic': ('model_calibration.sr_diagnostic', 'run_real'),
    'collaboration': ('simulation', 'simulate_collaboration'),
    'fixed_policy': (__name__, 'train_fixed_policy'),
    'sr_round': (__name__, 'train_sr_round'),
    'transfer': ('experiment_analysis.transfer_learning', 'run_layout_transfer_repetitions'),
}


def Simulate(scenario, *args, simulation_duration=None, protocol='single_class', **options):
    """Run the selected training protocol, preserving its result and cache format.

    The default trains one RAPSOVA class; ``coexistence`` trains one class and
    one SR channel, and ``multiclass`` consumes a prepared shared training batch.
    ``multiclass_sequences`` trains per-event threshold tuples and caches compact
    class metrics with the applied-threshold audit.
    Diagnostic protocols return (uploaded bytes, shared learning performance)
    unless return_details=True. ``fixed_policy`` and ``sr_round`` are shared
    calibration/transfer primitives. ``online_policy`` applies per-class bandits
    at real upload events. Xi-only online learning belongs to Predict.

    simulation_duration is an optional physical-time deadline in seconds from
    scenario time zero. None uses the scenario duration. Existing event/episode
    caps still apply; unfinished visits are never force-uploaded at the deadline.
    Backend, threshold exhaustion, clocks, seeds, and all numerical defaults
    come from the existing engine and the caller's settings.
    """
    if simulation_duration is not None:
        from scenario_duration import resolve_simulation_duration
        options['simulation_duration'] = resolve_simulation_duration(simulation_duration, float('inf'))
    return dispatch('Simulate', _PROTOCOLS, protocol, scenario, *args, **options)


def run_threshold_experiment(scenario, threshold, *, parameters_loader, project_root,
                             training_seed=None, omega=0., max_steps=None,
                             fixed_cca_dbm=-82., progress=True, simulation_duration=None):
    """Experiment 1's cache/provenance protocol, independent of notebook globals."""
    import copy
    import random
    from pathlib import Path
    import numpy as np
    import torch
    from experiment_cache import training_signature, load_or_train
    from experiment_analysis.single_class import generation_signature, single_class_fallback
    from scenario_duration import simulation_prefix

    scenario = simulation_prefix(scenario, simulation_duration)

    current_params, current_seed, current_target = parameters_loader()
    if (any(scenario['simulation_params'].get(key) != value
            for key, value in current_params.items())
            or scenario.get('experiment_seed') != current_seed
            or scenario.get('experiment_target_class') != current_target):
        raise ValueError('JSON settings changed or TRAINING_BACKEND changed since generation. '
                         'Rerun the generation cell first.')
    training_seed = current_seed if training_seed is None else training_seed
    signature = training_signature(
        scenario, current_params, current_target, threshold=threshold, omega=omega,
        max_steps=max_steps, fixed_cca_dbm=fixed_cca_dbm, seed=training_seed,
        project_root=project_root,
        functions=(Simulate, single_class_fallback, run_threshold_experiment))
    if current_params.get('radio_backend') == 'ns3':
        from ns3_backend.client import check_runtime, source_fingerprint
        signature['ns3_runtime'] = check_runtime(current_params)
        signature['ns3_sources'] = source_fingerprint()

    def execute_training():
        random.seed(training_seed)
        np.random.seed(training_seed)
        torch.manual_seed(training_seed)
        result = Simulate(scenario, target_class=current_target,
                          threshold=threshold, omega=omega, horizon=max_steps,
                          fixed_cca_dbm=fixed_cca_dbm, seed=training_seed, progress=progress)
        result.update(seed=training_seed, omega=omega, beta=current_params['beta'])
        result.update(simulation_parameters=copy.deepcopy(current_params),
                      scenario_signature=generation_signature(scenario['simulation_params'], current_seed))
        return result

    result = load_or_train(signature, Path(project_root) / 'Experiment 1/results/training_cache',
                           execute_training)
    print(f"Threshold={result['threshold']:g}: finished at "
          f"t={result['training_end_time']:.3f} s; "
          f"{len(result['history'])} target-class subcontroller visits; "
          f"{result['uploads']} accepted uploads.")
    return result


def train_fixed_policy(environment, parameters, agent_class, initial_parameters,
                       epsilon, episodes, steps_per_episode, decision_times, *,
                       seed, options=None, progress=True, copy_environment=True, simulation_duration=None):
    """Shared real-training primitive for calibration and layout transfer.

    The caller owns the seeded context, as in both original implementations.
    Copying is selectable because calibration trains a freshly generated local
    environment, whereas transfer compares branches of one shared layout.
    """
    from copy import deepcopy
    import numpy as np

    options = dict(options or {})
    duration_options = {} if simulation_duration is None else {'simulation_duration': simulation_duration}
    if parameters.get('radio_backend', 'python') == 'ns3':
        from ns3_backend.environment import train_fixed_agent
        return train_fixed_agent(
            agent_class, environment, parameters, initial_parameters, epsilon,
            episodes, steps_per_episode, decision_times, seed=seed,
            options=options, progress=progress, **duration_options)
    environment = deepcopy(environment) if copy_environment else environment
    agent = agent_class(env=environment, initial_parameters=deepcopy(initial_parameters),
                        epsilon_start=epsilon, **options)
    loaded = deepcopy(agent.get_parameters())
    rewards = agent.train(episodes, max_steps=steps_per_episode,
                          decision_times=decision_times, verbose=False, progress=progress, **duration_options)
    return {'episode_rewards': np.asarray(rewards, dtype=float),
            'initial_parameters': loaded,
            'final_parameters': deepcopy(agent.get_parameters()),
            'initial_epsilon': epsilon, 'final_epsilon': float(agent.epsilon),
            'training_end_time': getattr(agent, 'training_end_time', float(decision_times[-1])),
            'partial_episode_reward': getattr(agent, 'partial_episode_reward', 0.)}


def train_sr_round(branch, q, *, simulation_duration=None):
    """Advance one calibration federation round on the existing radio clock."""
    import numpy as np
    from scenario_duration import resolve_simulation_duration
    controller, env = branch['controller'], branch['association_environment']
    available = controller.end_time
    if not np.isfinite(available):
        available = (q+1) * controller.Q * controller.dt
    end = resolve_simulation_duration(simulation_duration, available)
    stop_slot = min((q+1) * controller.Q, int(np.floor((end + 1e-12) / controller.dt)))
    if stop_slot <= q * controller.Q:
        return None
    if len(controller.round_records) != q or not q * controller.Q - 1 <= controller.last_finished_slot < (q+1) * controller.Q:
        raise RuntimeError('SR rounds must continue from the exact preceding slot')
    for slot in range(controller.last_finished_slot + 1, stop_slot):
        t = slot * controller.dt
        association = env.get_max_rssi_association_matrix(t)
        for i, sta in enumerate(env.stas):
            sta.assign_to_ap(env.aps[int(association[i].argmax())], t)
        for ap in env.aps:
            ap.update_load()
        controller(t, env.stas, env.aps)
        controller.finish_slot((slot + 1) * controller.dt, env.aps)
    if stop_slot < (q+1) * controller.Q:
        return None  # A partial round has no completed federation/calibration record.
    if len(controller.round_records) != q + 1:
        raise RuntimeError('The SR aggregation boundary was not completed')
    controller.history.clear()
    controller.reward_history.clear()
    return controller.round_records[q]
