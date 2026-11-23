"""Shared positive-exponent averages in both TEST and normal modes.

Client history and event references follow Cosmic Octopi's Octopus.update and
Oracle.step. Eligible episode contributions are averaged across clients and events, without an
outer negation. Adapted portions: Copyright (c) 2026 Mohamed Bellouch, MIT;
see third_party/cosmic_octopi_bandits/LICENSE.
"""
from collections import defaultdict, deque
from copy import deepcopy

import numpy as np


LEARNING_PERFORMANCE_DEFINITION = 'positive_exponent_episode_mean_unit_v1'
TEST_LEARNING_PERFORMANCE_DEFINITION = LEARNING_PERFORMANCE_DEFINITION


def learning_performance_definition(test=False):
    """One metric in both modes; retain test for existing callers."""
    return LEARNING_PERFORMANCE_DEFINITION


def combine_learning_performance(metrics):
    """Pool eligible episode totals and counts; never average unequal-sized means."""
    records = list(metrics)
    total = float(sum(record['learning_performance_sum'] for record in records))
    count = int(sum(record['learning_performance_count'] for record in records))
    return {'learning_performance': total / count if count else 0.,
            'learning_performance_sum': total, 'learning_performance_count': count}


def episode_contributions(rewards, lower, upper, *, test=False):
    """Unit-scale positive contributions; a missing or degenerate range scores zero."""
    rewards = np.asarray(rewards, dtype=float)
    if lower is None or upper is None or upper <= lower:
        return np.zeros_like(rewards)
    return np.exp((rewards - lower) / (upper - lower))


def normalize_learning_performance(values):
    """Radar display only: divide by the maximum; all-zero scores stay zero."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Learning performance must be finite and nonnegative.')
    magnitude = np.max(values, initial=0.)
    return values / magnitude if magnitude else np.zeros_like(values)


def metric_client_id(row, target_class):
    """Persistent RAPSOVA AP group or SR AP identity within one class."""
    if 'metric_client_id' in row:
        value = row['metric_client_id']
    elif len(target_class) == 2:
        value = row.get('AP_ids')
    else:
        value = row.get('ap_id')
    if value is None:
        raise ValueError('Learning performance requires persistent AP identities; rerun the configuration cell.')
    if len(target_class) == 2:
        return ('rapsova', tuple(sorted(value)))
    return ('sr', int(value))


class MetricRewardBatch(list):
    """Reward-list callbacks carrying the same identities as stored histories."""
    def __init__(self, rewards, client_ids, candidates=None):
        super().__init__(rewards)
        self.client_ids = list(client_ids)
        self.candidates = [True] * len(self) if candidates is None else list(candidates)
        if len(self.client_ids) != len(self) or len(self.candidates) != len(self):
            raise ValueError('Each reward sequence needs a client identity and candidate flag.')


def metrics_from_history(history, accounting, *, test=False):
    """Score completed candidates while preserving class upload accounting.

    Lower is each client's minimum over its latest two nonempty visits; upper
    is the maximum reward among current candidate responses, including rejected
    uploads. First-time clients and degenerate ranges score zero. An empty
    candidate retains its latest rewards if another candidate responds. Events
    with no candidate responses contribute zero and preserve client histories.
    """
    metrics = deepcopy(accounting)
    target = tuple(metrics['target_class'])
    groups = defaultdict(list)
    for row in history:
        if (tuple(row['MDP_class']) != target or not row['scheduled_upload_reached']
                or not row.get('metric_candidate', True)):
            continue
        rewards = np.asarray(row['cumulative_rewards'], dtype=float)
        if rewards.ndim != 1 or not np.isfinite(rewards).all():
            raise ValueError('Completed episode rewards must be finite one-dimensional sequences.')
        groups[float(row['scheduled_upload_time'])].append((metric_client_id(row, target), rewards))

    histories = {}
    for event in metrics['events']:
        candidates = groups.get(event['time'], [])
        if len({client for client, _ in candidates}) != len(candidates):
            raise ValueError('Each client must occur at most once per class event.')
        responses = [rewards for _, rewards in candidates if len(rewards)]
        upper = max((float(rewards.max()) for rewards in responses), default=None)
        for client, rewards in candidates:
            state = histories.setdefault(client, {'minima': deque(maxlen=2), 'rewards': None})
            if len(rewards):
                state['minima'].append(float(rewards.min()))
                state['rewards'] = rewards.copy()
        local_metrics = []
        for client, rewards in candidates:
            state = histories[client]
            lower = min(state['minima']) if len(state['minima']) == 2 else None
            eligible = upper is not None and lower is not None and upper > lower
            total = (float(episode_contributions(state['rewards'], lower, upper, test=test).sum())
                     if eligible else 0.)
            count = len(state['rewards']) if eligible else 0
            local_metrics.append({
                'client_id': client, 'received_episodes': len(rewards),
                'lower_reference_reward': lower,
                'learning_performance': total / count if count else 0.,
                'learning_performance_sum': total, 'learning_performance_count': count,
                'contributes': eligible,
            })
        performance = combine_learning_performance(local_metrics)
        for name in ('previous_event_min_reward', 'lower_reference_reward', 'best_reward_so_far', 'instability'):
            event.pop(name, None)
        event.update(response_max_reward=upper, candidate_agents=len(candidates),
                     client_metrics=local_metrics, **performance,
                     contributing_visits=sum(item['contributes'] for item in local_metrics))
    performance = combine_learning_performance(metrics['events'])
    metrics.pop('instability', None)
    metrics.pop('cosmic_learning_performance_scale', None)
    metrics.update(**performance, objective_negative_learning_performance=-performance['learning_performance'],
                   learning_performance_definition=learning_performance_definition(test),
                   learning_performance_test=bool(test),
                   learning_performance_aggregation='arithmetic mean over eligible episode contributions across clients and events',
                   contributing_visits=sum(event['contributing_visits'] for event in metrics['events']),
                   client_identity='AP group for RAPSOVA; physical AP for SR; histories separated by class')
    return metrics
