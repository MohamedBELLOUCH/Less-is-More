"""Local, versioned training-result caches and independent QDB snapshots."""

import hashlib
import json
import marshal
import os
from pathlib import Path
from project_paths import source_files, source_name
import platform
import tempfile
from types import CodeType
from numbers import Integral, Real

import joblib
import numpy as np
import torch


FORMAT_VERSION = 1


def _function_digest(function):
    # Notebook execution counts change filenames/line numbers, not behavior.
    def normalize(code):
        return code.replace(
            co_filename='', co_firstlineno=1, co_linetable=b'',
            co_consts=tuple(normalize(c) if isinstance(c, CodeType) else c
                            for c in code.co_consts))
    return hashlib.sha256(marshal.dumps(normalize(function.__code__))).hexdigest()


def training_signature(scenario, params, target_class, *, threshold, omega,
                       max_steps, fixed_cca_dbm, seed, project_root, functions):
    """Identify the actual trace, settings, implementation, and numerical runtime.

    Hash the in-memory trace, so edits to cached objects also invalidate results.
    Plotting cells, notebook outputs, evaluation settings, and threshold labels
    do not affect training identity. Source hashing is deliberately conservative.
    """
    for name, value in [('threshold', threshold), ('omega', omega), ('fixed_cca_dbm', fixed_cca_dbm)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite real number')
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError('Training seed must be an integer in [0, 2**32)')
    count = len(scenario['decision_times_dict'])
    if max_steps is not None and max_steps != -1:
        if isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps < 1:
            raise ValueError('MAX_STEPS must be a positive integer, None, or -1')
        count = min(count, int(max_steps))
    if count < 1:
        raise ValueError('Training must contain at least one event')
    root = Path(project_root)
    paths = source_files(root, ('spatial_reuse_dqn', 'experiment_analysis'))
    return {
        'format_version': FORMAT_VERSION,
        'scenario_digest': joblib.hash(scenario, hash_name='sha1'),
        'parameters_digest': joblib.hash(params, hash_name='sha1'),
        'target_class': list(target_class), 'threshold': float(threshold),
        'omega': float(omega), 'training_steps': count,
        'fixed_cca_dbm': float(fixed_cca_dbm), 'seed': int(seed),
        'source_digests': {source_name(p, root): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in paths},
        'notebook_functions': [_function_digest(f) for f in functions],
        'runtime': {'python': platform.python_version(), 'numpy': str(np.__version__),
                    'torch': str(torch.__version__), 'joblib': str(joblib.__version__),
                    'torch_threads': torch.get_num_threads(),
                    'default_dtype': str(torch.get_default_dtype())},
    }


def _cache_key(signature):
    return hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _training_only_result(result):
    # Evaluation is a separate experiment and is deliberately not part of this cache.
    return {k: v for k, v in result.items() if k not in ('frozen_evaluation', 'training_cache_hit')}


def _validate_result(result, signature):
    if (not isinstance(result, dict)
            or not {'qdb', 'history', 'qdb_quality_history', 'training_steps',
                    'training_end_time'}.issubset(result)
            or not hasattr(result['qdb'], 'QDB')
            or result['training_steps'] != signature['training_steps']):
        raise ValueError('incomplete training result or mismatched event count')


def load_or_train(signature, cache_dir, train):
    """Load an exact completed match, or train and atomically save before returning.

    These are trusted local project snapshots containing Python objects; loading
    maps tensors to CPU, including DQN/DQA weights and both AQL networks.
    """
    path = Path(cache_dir) / (_cache_key(signature) + '.pt')
    if path.is_file():
        try:
            payload = torch.load(path, map_location='cpu', weights_only=False)
            result = payload['result']
            if payload['format_version'] != FORMAT_VERSION or payload['signature'] != signature:
                raise ValueError('mismatched training signature')
            _validate_result(result, signature)
            result['training_cache_hit'] = True
            result['training_cache_path'] = str(path)
            print('Loaded identical saved training experiment:', path)
        except Exception as error:
            # A truncated/incompatible local snapshot must never masquerade as a hit.
            print(f'Cannot reuse training cache ({type(error).__name__}: {error}); training again.')
        else:
            from spatial_reuse_dqn.model_cache import publish_training_sr_model
            publish_training_sr_model(result, path)
            return result
    result = train()
    _validate_result(result, signature)
    result['training_cache_signature'] = signature
    result['training_cache_path'] = str(path)
    _atomic_torch_save({'format_version': FORMAT_VERSION, 'signature': signature,
                        'result': _training_only_result(result)}, path)
    from spatial_reuse_dqn.model_cache import publish_training_sr_model
    publish_training_sr_model(result, path)
    result['training_cache_hit'] = False
    print('Saved completed training experiment (including QDB):', path)
    return result


def save_training_snapshot(result, folder):
    """Export a complete result and a separate replica of the final committed QDB."""
    folder = Path(folder)
    _atomic_torch_save(_training_only_result(result), folder / 'training_result.pt')
    _atomic_torch_save(result['qdb'], folder / 'qdb.pt')
    if 'training_cache_signature' in result:
        # Also retain a human-readable description of the cache identity.
        (folder / 'training_signature.json').write_text(
            json.dumps(result['training_cache_signature'], indent=2, sort_keys=True) + '\n',
            encoding='utf-8')
