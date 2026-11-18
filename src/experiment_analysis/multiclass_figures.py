"""Paper figure dictionaries for five joint configurations and four comparisons."""
from copy import deepcopy

import numpy as np

from .coexistence import metric_row
from .coexistence_figures import METRIC_NAMES


def multiclass_figure_data(training_results, measurements, configurations, radar_design, *,
                           source_scenario_path, evaluation_seed):
    keys = list(configurations)
    if len(keys) != 5 or len(radar_design) != 4 or any(len(r['curves']) != 2 for r in radar_design):
        raise ValueError('The paper design requires five runs and four two-policy comparisons')
    if set(training_results) != set(keys) or set(measurements) != set(keys):
        raise ValueError('Train and evaluate all five configurations before preparing figures')
    first, reference = training_results[keys[0]], measurements[keys[0]]
    for key in keys:
        result, measured = training_results[key], measurements[key]
        if result['thresholds'] != configurations[key]:
            raise ValueError('Training results do not match the requested threshold design')
        for field in ('simulation_parameters', 'seed', 'training_end_time', 'sr_participation'):
            if result[field] != first[field]:
                raise ValueError(f'Incompatible training inputs: {field}')
        if (measured.get('evaluation_scope') not in ('final window of original deployment', 'final window of simulated prefix')
                or measured['evaluation_end_time'] != result['training_end_time']
                or measured['evaluation_end_time'] - measured['evaluation_start_time'] != 10.):
            raise ValueError('Use the final 10 seconds ending at the training cutoff for every configuration')
        for field in ('evaluation_times', 'evaluation_required_rates_mbps', 'evaluation_active_sta_mask',
                      'evaluation_sta_ids', 'evaluation_ap_ids'):
            np.testing.assert_array_equal(measured[field], reference[field], err_msg=f'Evaluation inputs differ: {field}')
        for field in ('sr_participation', 'evaluation_fixed_cca_dbm', 'evaluation_backend', 'sr_inference_ap_ids'):
            if measured[field] != reference[field]:
                raise ValueError(f'Incompatible frozen evaluation inputs: {field}')
        if measured['sr_participation'] != result['sr_participation']:
            raise ValueError('Evaluation provenance must match the sampled training clients')
        if measured.get('sr_policy_source') != reference.get('sr_policy_source'):
            raise ValueError('The shared SR policy changed; rerun all evaluation configurations together')
        for metric in ('total_overhead_bytes', 'learning_performance'):
            for framework in ('rapsova', 'sr'):
                np.testing.assert_allclose(result[f'{framework}_metrics'][metric],
                    sum(m[metric] for m in result[f'{framework}_class_metrics'].values()))
            np.testing.assert_allclose(result[metric],
                result['rapsova_metrics'][metric] + result['sr_metrics'][metric])
    raw = np.array([[metric_row(training_results[key], measurements[key])[name]
                     for name in METRIC_NAMES] for key in keys])
    if not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw[:, 4] > 1 + 1e-12):
        raise ValueError('Metrics must be finite and nonnegative; fairness must lie in [0, 1]')
    scale = raw.max(axis=0)
    scale[4] = 1.
    normalized = np.divide(raw, scale, out=np.zeros_like(raw), where=scale > 0)
    normalized[:, 4] = np.clip(normalized[:, 4], 0., 1.)
    figures = {}
    for order, radar in enumerate(radar_design, 1):
        selected = [curve['config'] for curve in radar['curves']]
        indices = [keys.index(key) for key in selected]
        name = f'figure_3_{order}'
        figures[name] = {
            'figure_name': name, 'schema_version': 1,
            'isolated_framework': radar['framework'], 'isolated_class': radar['target'],
            'policy_keys': selected, 'policy_labels': [c['label'] for c in radar['curves']],
            'metric_names': list(METRIC_NAMES),
            'metric_units': ['Mbps/STA', 'bytes', 'dimensionless', 'Mbps/STA', 'dimensionless'],
            'angles_rad': np.linspace(0., 2 * np.pi, 5, endpoint=False),
            'raw_values': raw[indices].copy(), 'normalized_values': normalized[indices].copy(),
            'all_policy_keys': keys.copy(), 'all_raw_values': raw.copy(),
            'all_normalized_values': normalized.copy(),
            'normalization': {'reference_values': scale.copy(), 'scope': 'all five configurations',
                              'methods': ['value / maximum'] * 4 + ['natural [0, 1] scale'],
                              'zero_maximum_rule': 'All-zero axes score zero.',
                              'outward_direction': 'larger raw values for every axis'},
            'thresholds': deepcopy(configurations),
            'training_parameters': deepcopy(first['simulation_parameters']),
            'training_seed': first['seed'], 'training_end_time': first['training_end_time'],
            'simulation_duration': first.get('simulation_duration', first['training_end_time']),
            'source_scenario_path': str(source_scenario_path),
            'sr_participation': deepcopy(first['sr_participation']),
            'overhead_adjustment': {'formula': 'RAPSOVA overhead + observed SR overhead / AP_PROP for AP_PROP > 0; RAPSOVA overhead at 0',
                'ap_prop': first['sr_participation']['ap_prop'],
                'all_observed_total_bytes': np.array([training_results[key]['total_overhead_bytes'] for key in keys]),
                'all_observed_sr_bytes': np.array([training_results[key]['sr_metrics']['total_overhead_bytes'] for key in keys]),
                'all_reported_total_bytes': raw[:, 1].copy()},
            'training_components': {key: {framework: deepcopy(training_results[key][f'{framework}_class_metrics'])
                                          for framework in ('rapsova', 'sr')} for key in selected},
            'training_cache_paths': {key: training_results[key].get('training_cache_path') for key in selected},
            'evaluation': {'scope': reference['evaluation_scope'], 'seed': evaluation_seed,
                'sr_policy_sources': {key: deepcopy(measurements[key].get('sr_policy_source')) for key in selected},
                'start_time_s': reference['evaluation_start_time'], 'end_time_s': reference['evaluation_end_time'],
                'backend': reference['evaluation_backend'], 'fixed_cca_dbm': reference['evaluation_fixed_cca_dbm'],
                'sr_policy_scope': 'all APs, using their channel global policy',
                'initial_packet_state': reference['initial_packet_state']},
        }
    return figures
