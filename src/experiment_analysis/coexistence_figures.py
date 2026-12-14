"""Style-free figure dictionaries for the four Experiment 2 comparisons."""
from copy import deepcopy

import numpy as np

from .coexistence import metric_row
from .learning_performance import learning_performance_definition
from .learning_performance import normalize_learning_performance, combine_learning_performance


METRIC_NAMES = ('Shannon throughput (Mbps/STA)', 'Overhead (bytes)', 'Learning performance',
                'Delivered throughput (Mbps/STA)', 'Jain fairness')


def performance_figure_data(training_results, measurements, threshold_pairs, *,
                            source_scenario_path, evaluation_seed, prediction_only=False):
    """Normalize once across all eight runs, then select each three-policy comparison."""
    r_values = list(dict.fromkeys(r for r, _ in threshold_pairs))
    s_values = list(dict.fromkeys(s for _, s in threshold_pairs))
    if len(r_values) != 2 or len(s_values) != 2 or set(threshold_pairs) != {
            (r, s) for r in r_values for s in s_values} or len(threshold_pairs) != 4:
        raise ValueError('Supply the four combinations of two RAPSOVA and two SR thresholds')
    keys = list(threshold_pairs) + [(r, None) for r in r_values] + [(None, s) for s in s_values]
    if set(training_results) != set(keys) or set(measurements) != set(keys):
        raise ValueError('All eight trained and evaluated configurations are required')
    first, reference = training_results[keys[0]], measurements[keys[0]]
    for key in keys:
        result, measured = training_results[key], measurements[key]
        if result.get('learning_performance_definition') != learning_performance_definition(prediction_only):
            raise ValueError('Learning metric changed; rerun the configuration cell')
        if (result.get('mode') == 'xi_prediction') != prediction_only:
            raise ValueError('Execution mode changed; rerun the eight configurations before preparing figures')
        if tuple(result['thresholds']) != key:
            raise ValueError('A training result is assigned to the wrong threshold configuration')
        for field in ('target_class', 'seed', 'training_end_time', 'simulation_parameters'):
            if result[field] != first[field]:
                raise ValueError(f'The training runs differ in {field}')
        if result.get('sr_participation') != first.get('sr_participation'):
            raise ValueError('All comparisons must use the same sampled SR clients')
        if first.get('sr_participation') is not None:
            if measured.get('sr_participation') != first['sr_participation']:
                raise ValueError('Evaluation participation differs from training')
            if measured.get('evaluation_fixed_cca_dbm') != reference.get('evaluation_fixed_cca_dbm'):
                raise ValueError('All comparisons must use the same evaluation baseline CCA')
        if prediction_only:
            if (not measured.get('evaluation_skipped') or result.get('mode') != 'xi_prediction'
                    or measured['window_mean_throughput_mbps'] != 0.
                    or measured['mean_jain_index'] != 0.
                    or measured['packet_delivery']['mean_delivered_throughput_per_sta_mbps'] != 0.):
                raise ValueError('Prediction-only figures require Xi results and zero skipped-evaluation metrics')
            if result['prediction'] != first['prediction']:
                raise ValueError('All predictions must use the same Xi settings')
        elif (measured.get('evaluation_scope') not in ('final window of original deployment', 'final window of simulated prefix')
                or measured['evaluation_end_time'] != result['training_end_time']
                or measured['evaluation_end_time'] - measured['evaluation_start_time'] != 10.):
            raise ValueError('Evaluate the final 10 seconds ending at the training cutoff for every run')
        if not prediction_only:
            for field in ('evaluation_times', 'evaluation_required_rates_mbps',
                          'evaluation_active_sta_mask', 'evaluation_sta_ids', 'evaluation_ap_ids'):
                np.testing.assert_array_equal(measured[field], reference[field],
                                              err_msg=f'Evaluation inputs differ: {field}')
        np.testing.assert_allclose(result['total_overhead_bytes'],
            result['rapsova_metrics']['total_overhead_bytes'] + result['sr_metrics']['total_overhead_bytes'])
        combined = combine_learning_performance((result['rapsova_metrics'], result['sr_metrics']))
        for field, value in combined.items():
            np.testing.assert_allclose(result[field], value)
    raw = np.array([[metric_row(training_results[key], measurements[key])[name]
                     for name in METRIC_NAMES] for key in keys], dtype=float)
    if (not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw[:, 4] > 1 + 1e-12)):
        raise ValueError('Metrics must be finite and nonnegative; Jain fairness must lie in [0, 1]')
    scale = raw.max(axis=0)
    scale[4] = 1.
    normalized = np.divide(raw, scale, out=np.zeros_like(raw), where=scale > 0)
    normalized[:, 2] = normalize_learning_performance(raw[:, 2])
    normalized[:, 4] = np.clip(normalized[:, 4], 0, 1)
    figures = {}
    for order, (r, s) in enumerate(threshold_pairs, start=1):
        selected = [(r, s), (r, None), (None, s)]
        indices = [keys.index(key) for key in selected]
        name = f'figure_2_{order}'
        figures[name] = {
            'figure_name': name, 'schema_version': 6, 'threshold_pair': (r, s),
            'learning_performance_definition': learning_performance_definition(prediction_only),
            'prediction_only': prediction_only, 'prediction': deepcopy(first.get('prediction')),
            'policy_keys': selected, 'policy_labels': ['RAPSOVA + SR', 'RAPSOVA only', 'SR only'],
            'metric_names': list(METRIC_NAMES),
            'metric_units': ['Mbps/STA', 'bytes', 'dimensionless', 'Mbps/STA', 'dimensionless'],
            'raw_values': raw[indices].copy(), 'normalized_values': normalized[indices].copy(),
            'angles_rad': np.linspace(0, 2 * np.pi, 5, endpoint=False),
            'normalization': {'reference_values': scale.copy(), 'scope': 'all eight configurations',
                              'methods': ['value / maximum', 'value / maximum',
                                          'value / maximum', 'value / maximum',
                                          'natural [0, 1] scale'],
                              'outward_direction': 'larger raw values for every axis',
                              'zero_maximum_rule': 'All-zero axes score zero.'},
            'all_policy_keys': keys.copy(), 'all_raw_values': raw.copy(),
            'all_normalized_values': normalized.copy(),
            'training_parameters': deepcopy(first['simulation_parameters']),
            'training_seed': first['seed'], 'target_class': tuple(first['target_class']),
            'sr_participation': deepcopy(first.get('sr_participation')),
            'overhead_adjustment': {
                'formula': ('RAPSOVA overhead + SR overhead'
                    if first.get('sr_participation', {}).get('ap_prop', 1.) == 1.
                    else 'RAPSOVA overhead + extrapolated SR overhead'),
                'ap_prop': first.get('sr_participation', {}).get('ap_prop', 1.),
                'all_observed_total_bytes': np.array([training_results[key]['total_overhead_bytes'] for key in keys]),
                'all_observed_sr_bytes': np.array([training_results[key]['sr_metrics']['total_overhead_bytes'] for key in keys]),
                'all_reported_total_bytes': raw[:, 1].copy()},
            'training_end_time': first['training_end_time'],
            'simulation_duration': first.get('simulation_duration', first['training_end_time']),
            'source_scenario_path': str(source_scenario_path),
            'training_components': {key: {
                framework: {metric: training_results[key][f'{framework}_metrics'][metric]
                            for metric in ('total_overhead_bytes', 'learning_performance')}
                for framework in ('rapsova', 'sr')} for key in selected},
            'training_cache_paths': {key: training_results[key].get('training_cache_path') for key in selected},
            'evaluation': {'scope': reference['evaluation_scope'], 'seed': evaluation_seed,
                           'sr_policy_sources': {key: deepcopy(measurements[key].get('sr_policy_source')) for key in selected},
                           'start_time_s': reference['evaluation_start_time'],
                           'end_time_s': reference['evaluation_end_time'],
                           'backend': reference['evaluation_backend'],
                           'fixed_cca_dbm': reference.get('evaluation_fixed_cca_dbm'),
                           'skipped': prediction_only,
                           'sr_policy_scope': None if prediction_only else 'all APs on the selected channel',
                           'initial_packet_state': reference['initial_packet_state']},
        }
    return figures
