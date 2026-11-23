"""Calibrated reward and objective prediction, without policy training."""
from ._dispatch import dispatch


_PROTOCOLS = {
    'class': (__name__, 'predict_class'),
    'rapsova': ('model_calibration.diagnostic', 'run_xi_prediction'),
    'sr': ('model_calibration.sr_diagnostic', 'run_prediction'),
    'rewards': ('model_calibration.prediction', 'simulate_rewards_from_xi'),
    'objective': (__name__, 'predict_objective'),
    'online_policy': (__name__, 'predict_online_policy'),
    'coexistence': ('experiment_analysis.coexistence_prediction', 'predict_arm'),
    'multiclass': ('experiment_analysis.coexistence_prediction', 'predict_configuration'),
    'multiclass_sequences': ('experiment_analysis.sequence_prediction', 'predict_sequence_configuration'),
}


def Predict(scenario, *args, simulation_duration=None, protocol='class', **options):
    """Predict rewards/objectives with the existing Xi models and random streams.

    ``class`` takes (scenario, MDP_class, Xi, sequence). Literal thresholds are
    the default; normalized=True explicitly applies the configured class scale.
    ``rapsova`` and ``sr`` retain the full diagnostic interfaces and callbacks.
    ``rewards`` takes (Xi, features, episode_count). ``objective`` and
    ``online_policy`` consume a prepared predictor and reuse its class traces.
    ``coexistence`` takes (prepared Experiment 2 inputs, RAPSOVA threshold,
    SR threshold) and returns prediction metrics for the enabled frameworks,
    without regression noise.
    ``multiclass`` takes (prepared Experiment 3 inputs, per-class thresholds)
    and predicts all RAPSOVA/SR class components without regression noise.
    Setting every threshold of one framework to None disables that framework.
    ``multiclass_sequences`` replays Experiment 4's complete per-event threshold
    sequences and caches each TEST result independently from real training.

    Diagnostic learning performance uses the shared metric with its lower
    reference covering each client's latest two nonempty candidate visits;
    the upper reference is the maximum current candidate response.
    All protocols use mean exp(z), including TEST predictions.
    Optimization adapters negate that score for minimization.
    Residual covariance is optional: class/diagnostic/reward protocols accept
    residual_covariance=Sigma for the paper's calibrated log-target noise.
    Existing calls without it retain their original random streams.

    simulation_duration is a deadline in seconds from scenario time zero, as
    in Simulate. None uses the available scenario; existing event limits still
    apply. The rewards primitive requires episode_end_times to map seconds to
    completed episodes because Xi alone does not define a physical clock.
    """
    if simulation_duration is not None:
        from scenario_duration import resolve_simulation_duration
        options['simulation_duration'] = resolve_simulation_duration(simulation_duration, float('inf'))
    return dispatch('Predict', _PROTOCOLS, protocol, scenario, *args, **options)


def predict_class(scenario, MDP_class, Xi, sequence, *, seed=2042,
                  fixed_cca_dbm=-82., sr_trace=None, progress=False,
                  normalized=False, threshold_scaling=None, **options):
    """One shared class dispatch for objective clouds and calibration sweeps."""
    from copy import deepcopy
    import hashlib
    import numpy as np
    from experiment_analysis.single_class import validate_class_sequence
    from experiment_analysis.objective_space_settings import actual_threshold_sequence

    matrix = np.asarray(Xi, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Xi must be a finite 4x4 matrix.')
    if scenario['simulation_params'].get('radio_backend', 'python') != 'python':
        raise ValueError('Predict uses the Python diagnostic schedule.')
    if normalized:
        sequence = actual_threshold_sequence(sequence, MDP_class, threshold_scaling)
    elif threshold_scaling is not None:
        raise ValueError('threshold_scaling requires normalized=True')
    if isinstance(MDP_class, (tuple, list)):
        target = tuple(MDP_class)
        if options.get('simulation_duration') is None:
            sequence = validate_class_sequence(scenario, target, sequence, options.get('max_steps'))
        params = deepcopy(scenario['simulation_params'])
        params['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]]}
        options.setdefault('max_steps', None)
        calibration = {'target_class': target, 'Xi': matrix.copy(), 'parameters': params,
                       'matrix_sha256': hashlib.sha256(matrix.tobytes()).hexdigest()}
        return Predict(scenario, calibration,
                       protocol='rapsova', threshold_sequence=sequence, seed=seed,
                       fixed_cca_dbm=fixed_cca_dbm, progress=progress, **options)
    if {str(ch) for ch in scenario['simulation_params']['channel_freqs']} != {str(MDP_class)}:
        raise ValueError('The SR scenario must contain only the requested channel.')
    return Predict(scenario, matrix, sequence, protocol='sr', trace=sr_trace,
                   seed=seed, progress=progress, **options)


def predict_objective(predictor, threshold_sequences, Xi_matrices, *, simulation_duration=None):
    """Reuse a prepared multiclass replay; no normalization or sign change here."""
    options = {} if simulation_duration is None else {'simulation_duration': simulation_duration}
    return predictor._predict(threshold_sequences, Xi_matrices, **options)


def predict_online_policy(predictor, policy, matrices=None, **options):
    """Use explicit Xi matrices or those already held by a prepared predictor."""
    return predictor._train_policy(policy, matrices, **options)
