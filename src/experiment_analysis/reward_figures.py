"""Style-free data for cumulative reward and update-quality figures."""
from bisect import bisect_left
from copy import deepcopy

import numpy as np


def cumulative_reward_figure_data(result, *, expected_threshold=None,
                                 expected_parameters=None):
    """Extract recorded episode returns, local means, and actual upload decisions.

    Each local update retains its own physical episode-end times. A completed
    visit's quality is the mean of its completed episode returns; unfinished
    episodes never contribute. A truncated visit has no upload decision and must
    not be styled as a rejected update. The global curve is right-continuous:
    its left limit at an upload is the pre-commit quality used by the gate.
    """
    if expected_threshold is not None and result['threshold'] != expected_threshold:
        raise ValueError('Training result uses a different threshold. Rerun its training cell.')
    if (expected_parameters is not None
            and result.get('simulation_parameters') != expected_parameters):
        raise ValueError('Training result uses different simulation parameters. '
                         'Rerun generation and the corresponding training cell.')
    if not result.get('qdb_quality_history'):
        raise ValueError('Missing recorded global qualities. Rerun the training cell.')
    global_times = np.array([row['time'] for row in result['qdb_quality_history']], float)
    global_values = np.array([row['Q_QDB'] for row in result['qdb_quality_history']], float)
    end = float(result['training_end_time'])
    if (not np.isfinite(global_times).all() or not np.isfinite(global_values).all()
            or np.any(np.diff(global_times) < 0) or global_times[-1] > end):
        raise ValueError('Global quality history must have finite, ordered times within the run.')

    updates = []
    for row in result['history']:
        required = {'Q_local', 'Q_QDB_before_upload', 'upload_gate_passed',
                    'scheduled_upload_reached', 'scheduled_upload_time'}
        if not required.issubset(row):
            raise ValueError('Missing recorded update qualities or upload decisions. '
                             'Rerun the training cell.')
        times = np.array(row['episode_end_times'], dtype=float, copy=True)
        rewards = np.array(row['cumulative_rewards'], dtype=float, copy=True)
        if (times.ndim != 1 or rewards.ndim != 1 or len(times) != len(rewards)
                or not np.isfinite(times).all() or not np.isfinite(rewards).all()
                or np.any(np.diff(times) < 0) or np.any(times > end)):
            raise ValueError('Episode returns and times must be aligned, finite, and ordered.')
        local = float(row['Q_local'])
        mean = float(rewards.mean()) if len(rewards) else 0.
        if not np.isclose(local, mean, rtol=1e-10, atol=1e-10):
            raise ValueError('Recorded local quality is not the mean completed-episode return.')
        reached = bool(row['scheduled_upload_reached'])
        uploaded = row['upload_gate_passed']
        before = row['Q_QDB_before_upload']
        upload_time = float(row['scheduled_upload_time'])
        if reached:
            if not isinstance(uploaded, (bool, np.bool_)) or before is None:
                raise ValueError('A reached upload must record its decision and pre-upload quality.')
            before = float(before)
            index = max(0, bisect_left(global_times, upload_time) - 1)
            if not np.isclose(before, global_values[index], rtol=1e-10, atol=1e-10):
                raise ValueError('Pre-upload global quality disagrees with the recorded QDB history.')
            if bool(uploaded) != (local - before > float(result['threshold'])):
                raise ValueError('Recorded upload decision disagrees with the strict threshold gate.')
            uploaded = bool(uploaded)
        elif uploaded is not None:
            raise ValueError('A truncated visit cannot have an upload decision.')
        updates.append({
            'visit': row['visit'], 'identifier': tuple(row['identifier']),
            'start_time_s': float(row['start_time']),
            'episode_end_times_s': times, 'cumulative_rewards': rewards,
            'local_quality': local, 'global_quality_before_upload': before,
            'scheduled_upload_time_s': upload_time,
            'scheduled_upload_reached': reached, 'uploaded': uploaded,
        })
    if global_times[-1] < end:
        global_times = np.append(global_times, end)
        global_values = np.append(global_values, global_values[-1])
    return {
        'threshold': float(result['threshold']), 'target_class': tuple(result['target_class']),
        'seed': result.get('seed'), 'omega': result.get('omega'),
        'simulation_parameters': deepcopy(result.get('simulation_parameters', {})),
        'source_training_cache': result.get('training_cache_path'),
        'time_bounds_s': (float(global_times[0]), end),
        'updates': updates,
        'global_quality_times_s': global_times, 'global_quality_values': global_values,
        'uploaded_updates': sum(row['uploaded'] is True for row in updates),
        'completed_episodes': sum(len(row['cumulative_rewards']) for row in updates),
    }
