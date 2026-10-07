"""Target-class overhead and learning performance (paper Eqs. 30-33).

An update is the pair (network parameters, quality) in Eq. 19. We count the
uncompressed tensor payload plus one float64 quality scalar (8 bytes), without
Python/pickle containers, optimizer/replay state, downloads, or packet headers.
For a fixed MDP class, all local models have the same architecture as its QDB
entry. AQL's state dict contains both its critic and its proposal.
"""

from collections.abc import Mapping

import numpy as np
import torch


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


def class_paper_metrics(result, target_class=None, *, event_times=None):
    """Compute event records and totals for exactly one class, without mutation.

    Group completed visits by their scheduled upload/trigger time, including
    non-uploading visits and visits with no completed episodes. Exclude visits
    truncated before their trigger. Simultaneous visits form a single event.

    At event p>=2: lower is the minimum episode reward at event p-1; upper is
    max(0, all episode rewards from completed visits through event p). If lower
    < upper, f_p sums each current visit's mean exp((reward-upper)/(upper-lower)).
    A visit with no episodes contributes nothing. An empty preceding event has
    lower=+infinity, so the restricted sum in Eq. 31 is empty and f_p=0.

    total_overhead_bytes sums Eq. 30 over *all* observed events. Eq. 35 instead
    pairs o_(p-1) with f_p, excluding the final event's upload cost; that distinct
    overhead is also returned as objective_overhead_bytes for reproducibility.
    Optional event_times explicitly includes scheduled empty rounds. Empty
    rounds contribute zero and reset the preceding-event lower reference.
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
    previous_min = float('inf')
    best_so_far = 0.
    for p, (t, visits) in enumerate(sorted(groups.items()), start=1):
        nonempty = [rewards for rewards, _ in visits if len(rewards)]
        if nonempty:
            best_so_far = max(best_so_far, max(float(r.max()) for r in nonempty))
        eligible = p >= 2 and previous_min < best_so_far
        performance = (sum(float(np.exp((r - best_so_far) / (best_so_far - previous_min)).mean())
                           for r in nonempty) if eligible else (0. if p >= 2 else None))
        uploads = sum(uploaded for _, uploaded in visits)
        events.append({
            'event': p, 'time': t, 'completed_visits': len(visits),
            'visits_with_episodes': len(nonempty),
            'completed_episodes': sum(len(r) for r in nonempty),
            'uploads': uploads, 'overhead_bytes': uploads * update_bytes,
            'previous_event_min_reward': previous_min if p >= 2 and np.isfinite(previous_min) else None,
            'best_reward_so_far': best_so_far,
            'learning_performance': performance,
            'contributing_visits': len(nonempty) if eligible else 0,
        })
        previous_min = min((float(r.min()) for r in nonempty), default=float('inf'))
    total_performance = sum(e['learning_performance'] for e in events[1:])
    return {
        'target_class': pair, 'model_payload_bytes': model_bytes,
        'quality_payload_bytes': quality_bytes, 'local_update_bytes': update_bytes,
        'triggering_events': len(events),
        'uploaded_updates': sum(e['uploads'] for e in events),
        'total_overhead_bytes': sum(e['overhead_bytes'] for e in events),
        'learning_performance': total_performance,
        'objective_overhead_bytes': sum(e['overhead_bytes'] for e in events[:-1]),
        'objective_negative_learning_performance': -total_performance,
        'contributing_visits': sum(e['contributing_visits'] for e in events),
        'truncated_visits_excluded': skipped,
        'events': events,
    }
