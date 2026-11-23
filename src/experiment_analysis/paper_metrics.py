"""Shared class upload accounting and positive mean learning performance.

An update is the pair (network parameters, quality) in Eq. 19. We count the
uncompressed tensor payload plus one float64 quality scalar (8 bytes), without
Python/pickle containers, optimizer/replay state, downloads, or packet headers.
For a fixed MDP class, all local models have the same architecture as its QDB
entry. AQL's state dict contains both its critic and its proposal.
"""

from collections.abc import Mapping

import numpy as np
import torch


from .learning_performance import (LEARNING_PERFORMANCE_DEFINITION,
                                   learning_performance_definition, metrics_from_history)


def model_payload_bytes(parameters):
    """Count the raw stored values in a model parameter structure."""
    if isinstance(parameters, torch.Tensor):
        return parameters.numel() * parameters.element_size()
    if isinstance(parameters, np.ndarray):
        return parameters.nbytes
    if isinstance(parameters, Mapping):
        return sum(model_payload_bytes(value) for value in parameters.values())
    if isinstance(parameters, (tuple, list)):
        return sum(model_payload_bytes(value) for value in parameters)
    raise TypeError(f'Unsupported model payload value: {type(parameters).__name__}')


def class_paper_metrics(result, target_class=None, *, event_times=None, test=None):
    """Shared metric; retain the historical public name for existing callers.

    Group completed visits by trigger time, including rejected uploads and
    empty rounds. Exclude visits truncated before their trigger. Learning
    performance uses persistent client histories and fixed unit exponent scale.
    Total overhead includes every upload; objective overhead omits the final
    event to preserve the existing delayed-feedback convention.
    """
    pair = tuple(result['target_class'] if target_class is None else target_class)
    parameters = result['qdb'].QDB[pair][0][0]
    model_bytes = int(model_payload_bytes(parameters))
    quality_bytes = np.dtype(np.float64).itemsize
    update_bytes = model_bytes + quality_bytes
    groups = {}
    if event_times is not None:
        for time in event_times:
            time = float(time)
            if not np.isfinite(time) or time > result['training_end_time']:
                raise ValueError('Scheduled event time must be finite and within the run')
            groups.setdefault(time, [])
    skipped = 0
    for row in result['history']:
        if tuple(row['MDP_class']) != pair:
            continue
        if not row['scheduled_upload_reached']:
            skipped += 1
            continue
        t = float(row['scheduled_upload_time'])
        if not np.isfinite(t) or t > result['training_end_time']:
            raise ValueError('Completed visit has an invalid triggering time')
        if not isinstance(row['upload_gate_passed'], (bool, np.bool_)):
            raise ValueError('Completed visit must record its actual upload decision')
        rewards = np.asarray(row['cumulative_rewards'], dtype=float)
        if rewards.ndim != 1 or not np.isfinite(rewards).all():
            raise ValueError('Completed episode rewards must be a finite one-dimensional sequence')
        groups.setdefault(t, []).append((rewards, bool(row['upload_gate_passed'])))

    events = []
    for p, (time, visits) in enumerate(sorted(groups.items()), start=1):
        nonempty = [rewards for rewards, _ in visits if len(rewards)]
        uploads = sum(uploaded for _, uploaded in visits)
        events.append({
            'event': p, 'time': time, 'completed_visits': len(visits),
            'visits_with_episodes': len(nonempty),
            'completed_episodes': sum(len(rewards) for rewards in nonempty),
            'uploads': uploads, 'overhead_bytes': uploads * update_bytes,
        })
    accounting = {
        'target_class': pair, 'model_payload_bytes': model_bytes,
        'quality_payload_bytes': quality_bytes, 'local_update_bytes': update_bytes,
        'triggering_events': len(events),
        'uploaded_updates': sum(event['uploads'] for event in events),
        'total_overhead_bytes': sum(event['overhead_bytes'] for event in events),
        'objective_overhead_bytes': sum(event['overhead_bytes'] for event in events[:-1]),
        'truncated_visits_excluded': skipped, 'events': events,
    }
    if test is None:
        test = result.get('learning_performance_test', False)
    return metrics_from_history(result['history'], accounting, test=test)
