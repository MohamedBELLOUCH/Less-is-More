"""Small, atomic JSON registry of one selected Xi matrix per MDP class."""
import ast
import json
from numbers import Integral
import os
from pathlib import Path
from project_paths import PROJECT_ROOT
import tempfile

import numpy as np


DEFAULT_PATH = PROJECT_ROOT / 'Experiment 5' / 'calibration_results.json'


def class_key(mdp_class):
    """JSON identifiers: '(n, m)' for RAPSOVA, channel number as text for SR."""
    if isinstance(mdp_class, (tuple, list)):
        if (len(mdp_class) != 2 or any(isinstance(v, (bool, np.bool_))
                or not isinstance(v, Integral) or v < 2 for v in mdp_class)):
            raise ValueError('RAPSOVA class must be (number of STAs, number of APs), both >= 2')
        return f'({int(mdp_class[0])}, {int(mdp_class[1])})'
    if isinstance(mdp_class, str) and mdp_class.isdecimal() and int(mdp_class) > 0:
        return str(int(mdp_class))
    if isinstance(mdp_class, Integral) and not isinstance(mdp_class, (bool, np.bool_)) and mdp_class > 0:
        return str(int(mdp_class))
    raise ValueError('Use an (n, m) tuple for RAPSOVA or a positive channel number for SR')


def _matrix(value):
    matrix = np.asarray(value)
    if (matrix.shape != (4, 4) or matrix.dtype.kind not in 'iuf'
            or not np.isfinite(matrix).all()):
        raise ValueError('Each Xi must be a finite numeric 4x4 matrix')
    return matrix.astype(float).tolist()


def read_results(path=DEFAULT_PATH):
    """Read the dictionary without creating or modifying any files."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        values = json.loads(path.read_text(encoding='utf-8-sig'))
    except (ValueError, UnicodeError) as error:
        raise ValueError(f'Invalid calibration registry {path}; existing contents were preserved') from error
    if not isinstance(values, dict):
        raise ValueError('calibration_results.json must contain a dictionary of class keys to Xi matrices')
    # Validate the whole previous registry before merging; never erase a malformed file.
    return {key: _matrix(value) for key, value in values.items()}


def resolve_matrices(matrices, mdp_classes):
    """Resolve requested Xi matrices and their sources, using canonical JSON keys.

    Exact matches win. Missing RAPSOVA classes borrow the saved RAPSOVA Xi with
    the closest action-space cardinality m**n (absolute difference). Ties prefer
    fewer actions, then smaller (n, m). Missing SR classes borrow channel 38.
    Only original input entries are donors; substitutions never become donors.
    Returned arrays are independent copies and nothing is written to the registry.
    """
    def canonical(key):
        if isinstance(key, str) and key.startswith('('):
            try:
                key = ast.literal_eval(key)
            except (ValueError, SyntaxError) as error:
                raise ValueError(f'Invalid MDP class index: {key!r}') from error
        return class_key(key)

    available = {}
    for key, matrix in matrices.items():
        key = canonical(key)
        if key in available:
            raise ValueError(f'Duplicate aliases for class {key}')
        available[key] = np.asarray(_matrix(matrix), dtype=float)
    donors = []
    for key in available:
        if key.startswith('('):
            n, m = ast.literal_eval(key)
            donors.append((key, m**n, n, m))

    resolved, sources = {}, {}
    for mdp_class in mdp_classes:
        key = canonical(mdp_class)
        if key in available:
            source = key
        elif key.startswith('('):
            if not donors:
                raise ValueError(f'Cannot resolve Xi for {key}: no calibrated RAPSOVA '
                                 'matrix is available. Export at least one RAPSOVA Xi '
                                 'to calibration_results.json.')
            n, m = ast.literal_eval(key)
            source = min(donors, key=lambda donor: (
                abs(donor[1] - m**n), donor[1], donor[2], donor[3],
            ))[0]
        else:
            if '38' not in available:
                raise ValueError(f'Cannot resolve Xi for SR channel {key}: channel 38 '
                                 'is the fallback, but its matrix is missing. Export '
                                 'the channel 38 Xi to calibration_results.json.')
            source = '38'
        resolved[key] = available[source].copy()
        sources[key] = source
    return resolved, sources


def save_matrices(matrices, path=DEFAULT_PATH):
    """Merge {MDP identifier: Xi} into JSON; replace only supplied class entries.

    Values are nested numeric lists, not strings or nested metadata objects.
    Write/flush a temporary sibling before replacing the destination so an
    interrupted write cannot leave a partial JSON document. Calls are sequential
    in the notebook; no calibration or experiment is started by this function.
    """
    updates = {class_key(key): _matrix(value) for key, value in matrices.items()}
    path = Path(path)
    registry = read_results(path)
    registry.update(updates)
    _atomic_write_json(registry, path)
    return registry


def _atomic_write_json(values, path):
    path = Path(path)
    serialized = json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def selection_metadata_path(path=DEFAULT_PATH):
    path = Path(path)
    return path.with_name(path.stem + '_metadata.json')


def read_selection_metadata(path=DEFAULT_PATH):
    """Read saved winning grid points without altering the coefficient registry."""
    destination = selection_metadata_path(path)
    if not destination.exists():
        return {}
    try:
        records = json.loads(destination.read_text(encoding='utf-8-sig'))
    except (ValueError, UnicodeError) as error:
        raise ValueError(f'Invalid Xi selection metadata {destination}; existing contents were preserved') from error
    if not isinstance(records, dict) or any(not isinstance(row, dict) for row in records.values()):
        raise ValueError('Xi selection metadata must map class keys to selection records')
    return records


def save_selection_metadata(selections, path=DEFAULT_PATH):
    """Merge successful per-class selections, including a standalone copy of Xi."""
    records = read_selection_metadata(path)
    for mdp_class, row in selections.items():
        records[class_key(mdp_class)] = dict(row, Xi=_matrix(row['Xi']))
    destination = selection_metadata_path(path)
    _atomic_write_json(records, destination)
    return destination


def save_matrix(mdp_class, Xi, path=DEFAULT_PATH):
    identifier = tuple(mdp_class) if isinstance(mdp_class, list) else mdp_class
    return save_matrices({identifier: Xi}, path)


def save_best_matrix(mdp_class, matrices, records, path=DEFAULT_PATH):
    """Persist the lowest combined RMSPE among successful rows of a finished sweep.

    ``matrices`` and ``records`` share (depth, breadth) keys, as used by both
    notebook pipelines. Failed/invalid/undefined rows cannot win. Ties prefer
    fewer calibration visits, then smaller breadth/depth. Until the full sweep
    finishes, or if it has no finite score, an existing entry is left untouched.
    """
    finished = {'evaluated', 'calibration failed', 'prediction failed', 'invalid'}
    if any(row.get('Status') not in finished for row in records.values()):
        raise ValueError('Finish the breadth-depth sweep before selecting its best Xi')
    candidates = []
    for pair, row in records.items():
        score = row.get('Combined RMSPE (%)', np.nan)
        if row.get('Status') != 'evaluated' or not np.isfinite(score):
            continue
        if score < 0 or pair not in matrices:
            raise ValueError('A scored sweep row must have a nonnegative RMSPE and its matching Xi')
        depth, breadth = pair
        candidates.append((float(score), int(depth) * int(breadth), int(breadth), int(depth), pair))
    if not candidates:
        return None
    score, _, breadth, depth, pair = min(candidates)
    save_matrix(mdp_class, matrices[pair], path)
    return {'MDP class': class_key(mdp_class), 'Depth': depth, 'Breadth': breadth,
            'Combined RMSPE (%)': score, 'File': str(Path(path).resolve())}
