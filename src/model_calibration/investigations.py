"""Reusable Sobol/grid diagnostics. Nothing is generated or trained on import."""
from copy import deepcopy
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import qmc
from tqdm import tqdm, trange

from architectures import class_architectures
from .diagnostic import rmspe


def class_parameters(params, target):
    """Copy WLAN settings, increasing only the capacity needed for this class."""
    if (len(target) != 2 or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, Integral) or v < 2 for v in target)):
        raise ValueError('MDP class must be two integers >= 2: (STAs, APs)')
    result = deepcopy(params)
    result['controller_capacity'] = tuple(max(int(v), int(required)) for v, required
                                         in zip(params['controller_capacity'], target))
    if tuple(target) not in class_architectures(result):
        raise ValueError('The selected MDP class is not supported')
    return result


def sobol_sequences(count, length, seed=2026):
    for name, value in (('count', count), ('length', length)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'Sobol {name} must be a positive integer')
    if length > qmc.Sobol.MAXDIM:
        raise ValueError('The number of triggering events exceeds the Sobol dimension limit')
    return qmc.Sobol(int(length), scramble=True, seed=seed).random_base2(
        m=(int(count) - 1).bit_length())[:count].copy()


def real_batch(sequences, evaluate, steps, *, label):
    """Each callback receives (sequence, caller-owned tqdm). No nested bars."""
    sequences = np.asarray(sequences, float)
    if sequences.ndim != 2 or not len(sequences) or not np.isfinite(sequences).all():
        raise ValueError('Expected a finite two-dimensional threshold design')
    results = np.full((len(sequences), 2), np.nan)
    for i, sequence in enumerate(sequences):
        with tqdm(total=steps, desc=f'{label} Sobol {i + 1}/{len(sequences)}',
                  unit='step', leave=True, mininterval=.25, dynamic_ncols=True) as bar:
            bar.set_postfix_str('cache lookup / setup', refresh=True)
            result = np.asarray(evaluate(tuple(sequence), bar), float)
        if result.shape != (2,) or not np.isfinite(result).all():
            raise ValueError(f'Invalid real metrics for Sobol sequence {i + 1}')
        results[i] = result
    return results


def new_grid(depths, breadths, sequences, real, *, label):
    """Freeze this section's design; dictionaries are independent across classes."""
    for name, values in (('depths', depths), ('breadths', breadths)):
        values = np.asarray(values)
        if (values.ndim != 1 or not len(values) or values.dtype.kind not in 'iu'
                or len(set(values)) != len(values)):
            raise ValueError(f'{name} must contain distinct integers')
    depths, breadths = list(map(int, depths)), list(map(int, breadths))
    if min(depths) < 2 or min(breadths) < 1 or min(depths) * min(breadths) <= 4:
        raise ValueError('Require depth >= 2, breadth >= 1 and breadth * depth > 4')
    sequences, real = np.asarray(sequences, float), np.asarray(real, float)
    if (sequences.ndim != 2 or not len(sequences) or not sequences.shape[1]
            or real.shape != (len(sequences), 2)
            or not np.isfinite(sequences).all() or not np.isfinite(real).all()):
        raise ValueError('Complete the finite real batch for every threshold sequence first')
    records = {(d, b): {'Depth': d, 'Breadth': b, 'Status': 'pending calibration', 'Detail': '',
                       'Overhead RMSPE (%)': np.nan, 'Learning performance RMSPE (%)': np.nan,
                       'Combined RMSPE (%)': np.nan}
               for d in depths for b in breadths}
    return dict(depths=depths, breadths=breadths, sequences=sequences.copy(), real=real.copy(),
                label=label, records=records, Xi={}, predictions={}, errors={})


def grid_table(grid):
    return pd.DataFrame(grid['records'].values())


def calibrate_grid(grid, calibrate):
    """calibrate(breadth, depth) returns Xi; actual pipeline handles exact caching."""
    pairs = list(grid['records'])
    for i in trange(len(pairs), desc=f"{grid['label']} Xi grid", unit='pair'):
        pair = pairs[i]
        depth, breadth = pair
        record = grid['records'][pair]
        for name in ('Xi', 'predictions', 'errors'):
            grid[name].pop(pair, None)
        for column in record:
            if column.endswith('RMSPE (%)'):
                record[column] = np.nan
        record.update(Status='calibrating', Detail='')
        try:
            matrix = np.asarray(calibrate(breadth, depth), float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError('Calibration must return a finite 4x4 Xi')
            grid['Xi'][pair] = matrix.copy()
            record['Status'] = 'calibrated'
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            record.update(Status='calibration failed', Detail=str(error))
    return grid_table(grid)


def predict_grid(grid, predict):
    """predict(Xi, sequence) is independent of the reference training rewards."""
    for pair, matrix in grid['Xi'].items():
        depth, breadth = pair
        record = grid['records'][pair]
        record.update(Status='predicting', Detail='')
        grid['errors'].pop(pair, None)
        for column in record:
            if column.endswith('RMSPE (%)'):
                record[column] = np.nan
        predicted = np.full_like(grid['real'], np.nan)
        grid['predictions'][pair] = predicted
        try:
            for i in trange(len(predicted), desc=f"{grid['label']} d={depth}, b={breadth}",
                            unit='sequence'):
                result = np.asarray(predict(matrix, tuple(grid['sequences'][i])), float)
                if result.shape != (2,) or not np.isfinite(result).all():
                    raise ValueError(f'Invalid predicted metrics for sequence {i + 1}')
                predicted[i] = result
            errors = {name: rmspe(actual, estimated) for name, actual, estimated in (
                ('Overhead', grid['real'][:, 0], predicted[:, 0]),
                ('Learning performance', grid['real'][:, 1], predicted[:, 1]),
                ('Combined', grid['real'], predicted))}
            grid['errors'][pair] = errors
            record.update({f'{name} RMSPE (%)': value['rmspe_percent']
                           for name, value in errors.items()})
            record['Status'] = 'evaluated'
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            record.update(Status='prediction failed', Detail=str(error))
    return grid_table(grid)


def plot_heatmaps(grid):
    """Same three RMSPE panels and zero-reference handling as the original grid."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    table = grid_table(grid)
    columns = [('Overhead RMSPE (%)', 'Uplink overhead'),
               ('Learning performance RMSPE (%)', 'Learning performance'),
               ('Combined RMSPE (%)', 'Combined metrics')]
    panels = [table.pivot(index='Depth', columns='Breadth', values=column).reindex(
        index=grid['depths'], columns=grid['breadths']).to_numpy(float) for column, _ in columns]
    finite = np.concatenate(panels).ravel()
    finite = finite[np.isfinite(finite)]
    norm = Normalize(0, max(1., float(finite.max())) if len(finite) else 1.)
    cmap = plt.get_cmap('YlOrRd').with_extremes(bad='#e5e7eb')
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    figure.subplots_adjust(left=.06, right=.88, bottom=.20, top=.80, wspace=.32)
    for ax, values, (_, title) in zip(axes, panels, columns):
        picture = ax.imshow(np.ma.masked_invalid(values), norm=norm, cmap=cmap, aspect='auto')
        ax.set(title=title, xlabel='Breadth', ylabel='Depth')
        ax.set_xticks(range(len(grid['breadths'])), labels=grid['breadths'])
        ax.set_yticks(range(len(grid['depths'])), labels=grid['depths'])
        for row, depth in enumerate(grid['depths']):
            for col, breadth in enumerate(grid['breadths']):
                value = values[row, col]
                status = grid['records'][depth, breadth]['Status']
                text = (f'{value:.3g}%' if np.isfinite(value) else
                        {'calibration failed': 'Calib. failed', 'prediction failed': 'Pred. failed',
                         'evaluated': 'Undefined'}.get(status, 'Not evaluated'))
                ax.text(col, row, text, ha='center', va='center', fontsize=9,
                        color='white' if np.isfinite(value) and norm(value) > .55 else '#111827')
    figure.colorbar(picture, cax=figure.add_axes([.91, .20, .015, .60]),
                   label='RMSPE (%) — lower is better')
    figure.suptitle(f"Calibration accuracy — {grid['label']}\n"
                   f"{len(grid['sequences'])} shared Sobol sequences; "
                   f"{grid['sequences'].shape[1]} triggering events", fontsize=15, y=.96)
    figure.text(.5, .06, 'Grey cells: failed, incomplete, or undefined; see the results table.',
                ha='center', fontsize=10, color='#4b5563')
    return figure
