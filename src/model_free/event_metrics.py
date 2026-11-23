"""Incremental event bookkeeping using the shared learning-performance metric."""
from types import SimpleNamespace
import numpy as np
from experiment_analysis.paper_metrics import class_paper_metrics
from experiment_analysis.learning_performance import MetricRewardBatch


class EventMetrics:
    """Use the shared metric for preview feedback and committed uploads."""
    def __init__(self):
        self.rows, self.times, self.pending, self.metrics = {}, {}, {}, {}

    @staticmethod
    def pair(key):
        return key if isinstance(key, tuple) else (key,)

    def compute(self, key, parameters, rows, times):
        pair = self.pair(key)
        qdb = SimpleNamespace(QDB={pair: [[parameters, 0.]]})
        return class_paper_metrics({'target_class': pair, 'qdb': qdb,
            'history': rows, 'training_end_time': times[-1]}, event_times=times)

    def before(self, key, time, rewards, parameters):
        if not isinstance(rewards, MetricRewardBatch):
            raise ValueError('Online learning metrics require persistent client identities.')
        rows = [{'MDP_class': self.pair(key), 'scheduled_upload_reached': True,
                 'scheduled_upload_time': float(time), 'upload_gate_passed': False,
                 'cumulative_rewards': np.asarray(r, float).copy(),
                 'metric_client_id': client, 'metric_candidate': bool(candidate)}
                for r, client, candidate in zip(rewards, rewards.client_ids, rewards.candidates)]
        times = self.times.get(key, []) + [float(time)]
        history = self.rows.get(key, []) + rows
        metrics = self.compute(key, parameters, history, times)
        self.pending[key] = (rows, parameters, times)
        return metrics['events'][-1]['learning_performance']

    def after(self, key, uploaded):
        rows, parameters, times = self.pending.pop(key)
        if len(rows) != len(uploaded):
            raise ValueError('Reward rows and upload decisions must correspond')
        for row, accepted in zip(rows, uploaded):
            row['upload_gate_passed'] = bool(accepted)
        self.rows.setdefault(key, []).extend(rows)
        self.times[key] = times
        self.metrics[key] = self.compute(key, parameters, self.rows[key], times)
        return self.metrics[key]['events'][-1]['overhead_bytes']
