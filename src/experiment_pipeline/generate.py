"""Generate exogenous scenarios, cached scenarios, and evaluation layouts.

The physical generators remain independent of policies. Parameter dictionaries,
duration, seeds, placement, mobility, and cache compatibility rules retain their
existing meanings; this stage never substitutes values from the paper.
"""
from ._dispatch import dispatch


_PROTOCOLS = {
    'scenario': ('scenario_generation', 'generate_and_save_scenario'),
    'cached_scenario': ('experiment_analysis.single_class', 'load_or_generate_experiment_scenario'),
    'single_channel_scenario': ('experiment_analysis.coexistence_scenario', 'reuse_single_channel_scenario'),
    'sampled_sr_scenario': ('experiment_analysis.coexistence_scenario', 'reuse_sampled_sr_scenario'),
    'multiclass_scenario': ('experiment_analysis.multiclass_scenario', 'retained_multiclass_scenario'),
    'cached_multiclass_scenario': ('experiment_analysis.multiclass_scenario', 'load_or_generate_multiclass_scenario'),
    'fixed_cluster': ('fixed_cluster', 'fixed_mobile_cluster'),
    'evaluation_cluster': (__name__, 'make_target_evaluation_network'),
    'evaluation_network': ('experiment_analysis.multiclass_evaluation', 'make_evaluation_network'),
    'calibration_geometry': ('model_calibration.geometry', 'generate_cluster_pairs'),
    'calibration_cluster': ('model_calibration.rapsova', 'make_cluster'),
    'scenario_batch': ('model_free.settings', 'prepare_scenarios'),
    'sequence_scenarios': ('experiment_analysis.calibration_error', 'generate_scenarios'),
    'calibration_scenarios': ('experiment_analysis.calibration_error', 'generate_scenarios'),
}


def Generate(parameters, *args, protocol='scenario', **options):
    """Generate a scenario/layout using an explicit, preserved protocol.

    ``scenario``: (parameters, ..., save=True) -> scenario dictionary.
    ``cached_scenario``: (parameters, seed, target_class, folder) -> (scenario, path).
    ``single_channel_scenario``: (parameters, source_path, ...) -> (scenario, path).
    ``sampled_sr_scenario``: (parameters, source_path, ...) -> retained channels, sampled SR clients.
    ``multiclass_scenario``: (parameters, source_path, ...) -> retained deployment, expanded capacity, sampled clients.
    ``cached_multiclass_scenario``: (parameters, source_path=None, ...) -> compatible cached/source deployment or a new one.
    ``fixed_cluster``: (parameters, num_interactions, ...) -> (environment, times).
    ``evaluation_cluster``: (parameters, target_class, ...) -> environment.
    ``evaluation_network``: (parameters, duration=..., seed=...) -> network.
    ``calibration_geometry`` / ``calibration_cluster`` build calibration inputs.
    ``scenario_batch``: (parameters_path, ...) -> prepared training/evaluation sets.
    ``sequence_scenarios`` / ``calibration_scenarios``: (setup, folder, ...) -> seeded deployments for a shared design.

    Scenario caches retain only the latest complete object per cache directory,
    replacing earlier setups and seeds. Multi-scenario batches remain in memory.

    Arguments after parameters retain the selected engine's signature. Select
    the protocol explicitly so changing an input's shape cannot switch models.
    """
    return dispatch('Generate', _PROTOCOLS, protocol, parameters, *args, **options)


def make_target_evaluation_network(params, target_class, *, duration=10., seed=1042,
                                   fixed_cca_dbm=-82.):
    """Build the seeded, fixed-membership evaluation layout used by Experiment 1."""
    import copy
    import random
    import numpy as np

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Evaluation duration must be positive and finite')
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        np.random.seed(seed)
        random.seed(seed)
        environment, _ = Generate(
            params, protocol='fixed_cluster', num_interactions=0, num_stas=target_class[0], num_aps=target_class[1],
            beta=params['beta'], evaluation_duration=duration)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    for node in (*environment.stas, *environment.aps):
        node.CCA_threshold = fixed_cca_dbm
    environment.experiment_params = copy.deepcopy(params)
    return environment
