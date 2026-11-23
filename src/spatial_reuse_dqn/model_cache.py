"""Shared, frozen channel-38 policies, independent of notebook training caches."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
from pathlib import Path
from pickle import UnpicklingError

import torch

from project_paths import PROJECT_ROOT

DEFAULT_CACHE_DIR = PROJECT_ROOT / 'cache' / 'SR' / 'channel_38'
CHANNEL = 38


def _channel(mapping):
    return mapping.get(CHANNEL, mapping.get(str(CHANNEL)))


def save_trained_sr_model(result, source_path, *, cache_dir=None):
    """Save only a committed global policy with actual accepted SR updates."""
    source_path = Path(source_path).resolve()
    folder = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    if result.get('sr_enabled') is False or str(result.get('mode', '')).startswith('Xi'):
        return None
    accepted = sum(len(row['accepted']) for row in result.get('sr_federation_events', [])
                   if str(row['channel']) == str(CHANNEL))
    if not accepted:
        return None
    weights = _channel(result.get('sr_global_models', {}))
    if weights is None and result.get('mode') == 'real SR':
        entries = result['qdb'].QDB
        entry = entries.get((CHANNEL,), entries.get((str(CHANNEL),)))
        weights = entry[0][0] if entry else None
    config = result.get('sr_agent_config')
    if not weights or config is None:
        return None
    params = result['simulation_parameters']
    values = tuple(result.get('sr_cca_values', config.action_values or ()))
    if len(values) != config.action_count:
        return None
    state = {key: value.detach().cpu().clone() for key, value in weights.items()}
    if not all(torch.isfinite(value).all() for value in state.values()):
        return None
    # Exporting/reloading an old training result must not make it the newest model.
    original = Path(result.get('training_cache_path', source_path)).resolve()
    if original.is_file():
        source_path = original
    stamp = source_path.stat().st_mtime_ns
    digest = hashlib.sha256(str(source_path).encode())
    digest.update(repr(asdict(config)).encode())
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.numpy().tobytes())
    record = dict(format_version=1, channel=CHANNEL, state_dict=state,
        agent_config=deepcopy(config), cca_values=values, trained_at_ns=stamp,
        sr_time_step=params['sr_time_step'], frequency_ghz=_channel(params['channel_freqs']),
        initial_cca_dbm=result.get('initial_cca_dbm', params.get('calibration', {}).get('initial_cca_dbm', -82.)),
        accepted_updates=accepted, training_end_time=result['training_end_time'],
        source_path=str(source_path), source_seed=result.get('seed'),
        source_thresholds=deepcopy(result.get('thresholds', result.get('threshold_sequence'))))
    path = folder / f'{stamp:020d}_{digest.hexdigest()[:20]}.pt'
    if not path.exists():
        from experiment_cache import _atomic_torch_save
        _atomic_torch_save(record, path)
    return path


def publish_training_sr_model(result, source_path):
    """Project training caches publish automatically; temporary test runs stay local."""
    if Path(source_path).resolve().is_relative_to(PROJECT_ROOT):
        return save_trained_sr_model(result, source_path)
    return None


def _compatible(record, params, expected_config, cca_values):
    config = record['agent_config']
    expected = ('architecture', 'observation_dim', 'hidden_sizes', 'action_count')
    return (record['format_version'] == 1 and record['channel'] == CHANNEL
            and record['accepted_updates'] > 0
            and all(getattr(config, key) == getattr(expected_config, key) for key in expected)
            and tuple(record['cca_values']) == tuple(cca_values)
            and tuple(config.action_values or ()) == tuple(cca_values)
            and record['sr_time_step'] == params['sr_time_step']
            and record['frequency_ghz'] == _channel(params['channel_freqs']))


def import_existing_sr_models(*, project_root=PROJECT_ROOT, cache_dir=None, compatible_with=None):
    """Migrate completed project training caches, including other notebooks."""
    files = set()
    for experiment in Path(project_root).glob('Experiment *'):
        # The original Experiment 1 caches contain only RAPSOVA and can be huge.
        if experiment.name == 'Experiment 1':
            continue
        for path in experiment.rglob('*.pt'):
            if (any('training_cache' in part.lower() for part in path.parts)
                    or ('SR_38' in path.parts and path.parent.name == 'Real')):
                files.add(path)
    imported, skipped = [], []
    for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            result = payload.get('result', payload) if isinstance(payload, dict) else {}
            saved = save_trained_sr_model(result, path, cache_dir=cache_dir)
            if saved is not None:
                imported.append(saved)
                if compatible_with is not None and _compatible(
                        torch.load(saved, map_location='cpu', weights_only=False), *compatible_with):
                    break
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, EOFError, UnpicklingError, ImportError) as error:
            skipped.append((str(path), str(error)))
    return list(dict.fromkeys(imported)), skipped


def load_latest_sr_model(params, expected_config, cca_values, *, cache_dir=None):
    """Load the newest compatible trained model; never silently use random weights."""
    folder = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    paths = sorted(folder.glob('*.pt'), reverse=True)
    if not paths and folder.resolve() == DEFAULT_CACHE_DIR.resolve():
        import_existing_sr_models(compatible_with=(params, expected_config, cca_values))
        paths = sorted(folder.glob('*.pt'), reverse=True)
    for path in paths:
        try:
            record = torch.load(path, map_location='cpu', weights_only=False)
            config = record['agent_config']
            if not _compatible(record, params, expected_config, cca_values):
                continue
            state = record['state_dict']
            if not state or not all(torch.isfinite(value).all() for value in state.values()):
                continue
            from .agent import InstantDQNAgent
            with torch.random.fork_rng(devices=[]):
                agent = InstantDQNAgent(config, device='cpu')
                agent.online_network.load_state_dict(state, strict=True)
            record['cache_path'] = str(path.resolve())
            record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            return record
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, EOFError, UnpicklingError, ImportError):
            continue
    raise FileNotFoundError(
        'No compatible trained SR model for channel 38 is available in '
        f'{folder}. Please run SR training with AP_PROP > 0 in any experiment notebook '
        'first, allowing at least one channel-38 model upload, then rerun evaluation.')


def uses_cached_sr_policy(result):
    """The fixed-CCA RAPSOVA-only baseline never loads an SR policy."""
    params = result.get('simulation_parameters', {})
    prop = result.get('sr_participation', {}).get('ap_prop', params.get('sr_ap_prop', 1.))
    thresholds = result.get('thresholds')
    requested = (any(v is not None for v in thresholds.get('sr', {}).values()) if isinstance(thresholds, dict)
                 else thresholds[1] is not None if isinstance(thresholds, (tuple, list)) and len(thresholds) == 2
                 else result.get('sr_enabled', False))
    return prop == 0 and requested


def cached_evaluation_view(result, params, *, cache_dir=None):
    """Separate evaluation weights from this run's zero-SR training metrics."""
    if not uses_cached_sr_policy(result):
        return result, None
    cached = load_latest_sr_model(params, result['sr_agent_config'], result['sr_cca_values'], cache_dir=cache_dir)
    view = dict(result, sr_global_models={CHANNEL: cached['state_dict']},
                sr_agent_config=cached['agent_config'], sr_cca_values=cached['cca_values'],
                initial_cca_dbm=cached['initial_cca_dbm'])
    provenance = {key: deepcopy(value) for key, value in cached.items()
                  if key not in ('state_dict', 'agent_config', 'format_version')}
    return view, provenance
