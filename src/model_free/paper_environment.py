"""Real and TEST online environments; neither executes work at import time."""
from copy import deepcopy

import numpy as np

from experiment_analysis.learning_performance import combine_learning_performance
from experiment_analysis.multiclass import _train, limit_training_batch
from experiment_analysis.transfer_learning import _seeded
from experiment_pipeline import Predict
from threshold_sequences import maximum_threshold, SR_MAX_THRESHOLD
from model_calibration.results_registry import class_key
from spatial_reuse_dqn.participation import sr_overhead_scale
from .event_metrics import EventMetrics


def callbacks(policy, ap_prop):
    metrics = EventMetrics()
    policy.begin_scenario()

    def select(key, time, rewards, weights):
        return policy.select(key, time, metrics.before(key, time, rewards, weights))

    def observed(key, time, accepted):
        overhead = metrics.after(key, accepted)
        scale = 1. if isinstance(key, tuple) else sr_overhead_scale(ap_prop)
        policy.observe_upload(key, overhead * scale)

    return select, observed


def compact_metrics(components, ap_prop, *, audits=None):
    overhead = sum(row['total_overhead_bytes'] * (1. if isinstance(key, tuple) else sr_overhead_scale(ap_prop))
                   for key, row in components.items())
    score = combine_learning_performance(components.values())
    value = np.array([overhead, -score['learning_performance']], float)
    if not np.isfinite(value).all():
        raise FloatingPointError('Nonfinite objectives; no realization was discarded or replaced')
    fields = ('total_overhead_bytes', 'learning_performance', 'learning_performance_sum',
              'learning_performance_count', 'uploaded_updates')
    return dict(objectives=value, metrics={key: {field: row[field] for field in fields}
                for key, row in components.items()}, prediction_reward_limits=audits or {})


def simulate_policy(batch, policy, *, sr_options, seed=None, progress=False,
                    always_upload=False, simulation_duration=None):
    """Simulate's online_policy protocol: actual RAPSOVA training and SR FedAvg."""
    batch = dict(limit_training_batch(batch, simulation_duration))
    if seed is not None:
        batch['seed'] = int(seed)
    params = batch['scenario']['simulation_params']
    keys = policy.sequences if hasattr(policy, 'sequences') else policy.horizons
    thresholds = dict(rapsova={key: maximum_threshold(key) for key in keys if isinstance(key, tuple)},
                      sr=dict.fromkeys(params['channel_freqs'], SR_MAX_THRESHOLD))
    online = callbacks(policy, params['sr_ap_prop'])
    with _seeded(batch['seed']):
        result = _train(batch, thresholds, sr_options, progress, online_callbacks=online,
                        always_upload=always_upload)
    return compact_metrics({**result['rapsova_class_metrics'], **result['sr_class_metrics']}, params['sr_ap_prop'])


class TestEnvironment:
    """Use existing bounded Xi forecasts without residual regression noise."""
    def __init__(self, prepared):
        self.prepared = prepared
        self.engine = prepared['predictor']
        if not self.engine._prepared:
            self.engine._prepare()

    def _train_policy(self, policy, matrices=None, *, seed, always_upload=False,
                      simulation_duration=None):
        prepared, engine = self.prepared, self.engine
        params = prepared['simulation_parameters']
        if simulation_duration is not None and simulation_duration != prepared['simulation_duration']:
            raise ValueError('Rebuild prediction inputs after changing the duration')
        select, observed = callbacks(policy, params['sr_ap_prop'])
        components, audits = {}, {}
        for index, key in enumerate(prepared['classes']):
            name = class_key(key)
            count = engine.used_events[name]
            if not count:
                components[key] = dict(total_overhead_bytes=0, uploaded_updates=0,
                                       **combine_learning_performance(()))
                continue
            class_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            result = Predict(engine.prefixes[name], key, prepared['matrices'][name], np.zeros(count),
                sr_trace=engine.traces.get(name), seed=class_seed, progress=False, return_details=True,
                fixed_cca_dbm=params['fixed_cca_dbm'], threshold_callback=select,
                upload_callback=observed, simulation_duration=prepared['simulation_duration'],
                test=True, reward_bounds=prepared['reward_bounds'].get(key), always_upload=always_upload)
            components[key] = result['paper_metrics']
            if 'prediction_reward_limits' in result:
                audits[key] = deepcopy(result['prediction_reward_limits'])
        return compact_metrics(components, params['sr_ap_prop'], audits=audits)
