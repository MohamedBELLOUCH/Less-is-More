"""Paper figure dictionaries for joint-threshold and framework comparisons."""
from copy import deepcopy

import numpy as np

from .coexistence import metric_row
from .coexistence_figures import METRIC_NAMES
from .learning_performance import learning_performance_definition
from .learning_performance import normalize_learning_performance, combine_learning_performance
from .multiclass import configuration_frameworks


def multiclass_figure_data(training_results, measurements, configurations, radar_design, *,
                           source_scenario_path, evaluation_seed, prediction_only=False,
                           test_plot_degradation=None):
    keys = list(configurations)
    framework_comparison = all(len(r['curves']) == 3 for r in radar_design)
    expected_count, curve_count = (10, 3) if framework_comparison else (5, 2)
    if (len(keys) != expected_count or len(radar_design) != 4
            or any(len(r['curves']) != curve_count for r in radar_design)):
        raise ValueError('Use four panels and collect each distinct policy configuration')
    if set(training_results) != set(keys) or set(measurements) != set(keys):
        raise ValueError('Collect metrics for every configuration before preparing figures')
    first, reference = training_results[keys[0]], measurements[keys[0]]
    sr_reference = None
    for key in keys:
        result, measured = training_results[key], measurements[key]
        enabled = configuration_frameworks(configurations[key])
        if result.get('learning_performance_definition') != learning_performance_definition(prediction_only):
            raise ValueError('Learning metric changed; rerun the configuration cell')
        if (result.get('mode') == 'xi_prediction') != prediction_only:
            raise ValueError('Execution mode changed; rerun the configurations before preparing figures')
        if result['thresholds'] != configurations[key]:
            raise ValueError('Training results do not match the requested threshold design')
        if result['rapsova_enabled'] != enabled['rapsova']:
            raise ValueError('RAPSOVA training does not match the framework comparison')
        for field in ('simulation_parameters', 'seed', 'training_end_time', 'sr_participation'):
            if result[field] != first[field]:
                raise ValueError(f'Incompatible training inputs: {field}')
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
            raise ValueError('Use the final 10 seconds ending at the training cutoff for every configuration')
        if not prediction_only:
            for field in ('evaluation_times', 'evaluation_required_rates_mbps', 'evaluation_active_sta_mask',
                          'evaluation_sta_ids', 'evaluation_ap_ids'):
                np.testing.assert_array_equal(measured[field], reference[field], err_msg=f'Evaluation inputs differ: {field}')
            if enabled['sr']:
                if sr_reference is None:
                    sr_reference = measured
                for field in ('sr_inference_ap_ids', 'sr_policy_source'):
                    if measured.get(field) != sr_reference.get(field):
                        raise ValueError(f'Incompatible SR evaluation inputs: {field}')
            elif measured['sr_inference_ap_ids'] or measured.get('sr_policy_source') is not None:
                raise ValueError('The RAPSOVA-only baseline must not infer SR thresholds')
            if framework_comparison and measured['evaluation_fixed_cca_dbm'] != -81.:
                raise ValueError('Use -81 dBm for the fixed-CCA comparison')
        for field in ('sr_participation', 'evaluation_fixed_cca_dbm', 'evaluation_backend'):
            if measured[field] != reference[field]:
                raise ValueError(f'Incompatible frozen evaluation inputs: {field}')
        if measured['sr_participation'] != result['sr_participation']:
            raise ValueError('Evaluation provenance must match the sampled training clients')
        for framework in ('rapsova', 'sr'):
            records = list(result[f'{framework}_class_metrics'].values())
            if not enabled[framework] and any(
                    m['uploaded_updates'] or m['learning_performance_count'] for m in records):
                raise ValueError(f'Disabled {framework} must contribute no training metrics')
            np.testing.assert_allclose(result[f'{framework}_metrics']['total_overhead_bytes'],
                                      sum(m['total_overhead_bytes'] for m in records))
            for field, value in combine_learning_performance(records).items():
                np.testing.assert_allclose(result[f'{framework}_metrics'][field], value)
        np.testing.assert_allclose(result['total_overhead_bytes'],
            result['rapsova_metrics']['total_overhead_bytes'] + result['sr_metrics']['total_overhead_bytes'])
        for field, value in combine_learning_performance((result['rapsova_metrics'], result['sr_metrics'])).items():
            np.testing.assert_allclose(result[field], value)
    raw = np.array([[metric_row(training_results[key], measurements[key])[name]
                     for name in METRIC_NAMES] for key in keys])
    if (not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw[:, 4] > 1 + 1e-12)):
        raise ValueError('Metrics must be finite and nonnegative; Jain fairness must lie in [0, 1]')
    scale = raw.max(axis=0)
    scale[4] = 1.
    normalized = np.divide(raw, scale, out=np.zeros_like(raw), where=scale > 0)
    normalized[:, 2] = normalize_learning_performance(raw[:, 2])
    normalized[:, 4] = np.clip(normalized[:, 4], 0., 1.)
    calculated_normalized = normalized.copy()
    test_display = None
    if test_plot_degradation is not None:
        if not prediction_only:
            raise ValueError('Illustrative plot values require TEST prediction mode')
        if set(test_plot_degradation) != {'without_rapsova', 'without_sr'}:
            raise ValueError('Specify the TEST degradation without each framework')
        for value in test_plot_degradation.values():
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('TEST degradation fractions must lie in [0, 1]')
        for i, key in enumerate(keys):
            enabled = configuration_frameworks(configurations[key])
            association_score = 1. if enabled['rapsova'] else 1. - test_plot_degradation['without_rapsova']
            delivery_score = 1. if enabled['sr'] else 1. - test_plot_degradation['without_sr']
            normalized[i, [0, 4]] = association_score
            normalized[i, 3] = delivery_score
        test_display = {
            'source': 'user-specified illustrative TEST values; no network evaluation',
            'joint_normalized_reference': 1.,
            'degradation_fractions': deepcopy(test_plot_degradation),
            'metric_names': ['Mean throughput', 'Jain fairness', 'Delivered throughput'],
        }
    figures = {}
    for order, radar in enumerate(radar_design, 1):
        selected = [curve['config'] for curve in radar['curves']]
        indices = [keys.index(key) for key in selected]
        name = f'figure_3_{order}'
        figures[name] = {
            'figure_name': name, 'schema_version': 5 if framework_comparison else 4,
            'learning_performance_definition': learning_performance_definition(prediction_only),
            'prediction_only': prediction_only, 'prediction': deepcopy(first.get('prediction')),
            'isolated_framework': radar['framework'], 'isolated_class': radar['target'],
            'high_threshold_classes': [radar['target']],
            'policy_modes': [c.get('policy', 'joint') for c in radar['curves']],
            'enabled_frameworks': [configuration_frameworks(configurations[key]) for key in selected],
            'policy_keys': selected, 'policy_labels': [c['label'] for c in radar['curves']],
            'metric_names': list(METRIC_NAMES),
            'metric_units': ['Mbps/STA', 'bytes', 'dimensionless', 'Mbps/STA', 'dimensionless'],
            'angles_rad': np.linspace(0., 2 * np.pi, 5, endpoint=False),
            'raw_values': raw[indices].copy(), 'normalized_values': normalized[indices].copy(),
            'calculated_normalized_values': calculated_normalized[indices].copy(),
            'test_plot_overrides': deepcopy(test_display),
            'all_policy_keys': keys.copy(), 'all_raw_values': raw.copy(),
            'all_normalized_values': normalized.copy(),
            'all_calculated_normalized_values': calculated_normalized.copy(),
            'normalization': {'reference_values': scale.copy(), 'scope': f'all {len(keys)} configurations',
                              'methods': ['value / maximum', 'value / maximum',
                                          'value / maximum', 'value / maximum',
                                          'natural [0, 1] scale'],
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
            'prediction_reward_limits': {key: deepcopy(training_results[key].get('prediction_reward_limits'))
                                         for key in selected},
            'evaluation': {'scope': reference['evaluation_scope'], 'seed': evaluation_seed,
                'sr_policy_sources': {key: deepcopy(measurements[key].get('sr_policy_source')) for key in selected},
                'start_time_s': reference['evaluation_start_time'], 'end_time_s': reference['evaluation_end_time'],
                'backend': reference['evaluation_backend'], 'fixed_cca_dbm': reference['evaluation_fixed_cca_dbm'],
                'skipped': prediction_only,
                'sr_policy_scope': None if prediction_only else 'enabled SR policies: all APs in their channel',
                'initial_packet_state': reference['initial_packet_state']},
        }
        if test_display is not None:
            for column in (0, 3, 4):
                figures[name]['normalization']['methods'][column] = 'illustrative TEST value (joint = 1)'
    return figures
