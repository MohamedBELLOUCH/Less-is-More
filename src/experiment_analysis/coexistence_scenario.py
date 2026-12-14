"""Scenario caching and target-class fallback for the Experiment 2 notebook.

Retains Experiment 1's physical scenario/cache and cluster-boundary conventions.
"""
import copy
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from scenario_cache import cache_directory, resolve_scenario_path, retain_scenario, save_scenario
from .single_class import (scenario_duration_complete, single_class_fallback,
                           load_or_generate_experiment_scenario as _load_scenario)
from response_timing import RESPONSE_TIME_MODEL
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION, ap_channel
from spatial_reuse_dqn.participation import validate_ap_prop


def generation_signature(params, seed):
    # Exclude only known training-only settings; unknown/new settings invalidate
    # the cache conservatively. Target selection is separate from class horizons.
    return {
        "version": 3,
        "seed": seed,
        "response_time_model": RESPONSE_TIME_MODEL,
        "sr_schedule_version": SR_SCHEDULE_VERSION,
        "parameters": copy.deepcopy({key: value for key, value in params.items()
                                    if key not in ("beta", "radio_backend", "ns3", "python_radio_model", "reward_mode", "coupled_radio", "training_device", "fixed_cca_dbm", "sr_ap_prop", "sr_selected_channel")}),
    }


def load_or_generate_experiment_scenario(params, seed, target_class, folder):
    return _load_scenario(params, seed, target_class, folder, signature_function=generation_signature)


def reuse_sampled_sr_scenario(params, source_path, *, seed, target_class, folder,
                              original_channels=None):
    """Sample SR clients, rebuilding a missing deployment before any channel override."""
    prop = validate_ap_prop(params['sr_ap_prop'])
    channel = params['sr_selected_channel']
    if channel not in params['channel_freqs']:
        raise ValueError('The selected SR channel must exist in the physical deployment')
    folder = cache_directory(folder)
    physical = dict(params, channel_freqs=original_channels or params['channel_freqs'])
    source_hash = None
    if source_path is not None:
        source_path = resolve_scenario_path(source_path)
        with source_path.open('rb') as stream:
            source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    identity = {'protocol': 'sampled_sr_v1', 'source_sha256': source_hash,
                'generation': generation_signature(params, seed), 'target_class': list(target_class),
                'channel': channel, 'ap_prop': prop, 'selection_seed': int(seed),
                'background_cca_dbm': float(params['fixed_cca_dbm'])}
    if original_channels is not None:
        identity['original_channels'] = original_channels
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f'sampled_sr_{key}.pkl'
    if destination.is_file():
        with destination.open('rb') as stream:
            scenario = pickle.load(stream)
        if scenario.get('source_scenario_identity') != identity:
            raise ValueError('The sampled scenario cache does not match its source or AP selection')
        scenario['simulation_params'] = copy.deepcopy(params)
        return scenario, retain_scenario(destination)
    if source_path is not None:
        with source_path.open('rb') as stream:
            scenario = pickle.load(stream)
        compatible = (scenario_duration_complete(scenario, physical) and
                      generation_signature(scenario['simulation_params'], scenario.get('experiment_seed'))
                      == generation_signature(physical, seed))
        if not compatible:
            if original_channels is None:
                raise ValueError('Retain Experiment 1 physical settings, seed and complete duration')
            print('Incompatible Experiment 1 scenario. Using Experiment 2 settings.')
            return reuse_sampled_sr_scenario(params, None, seed=seed, target_class=target_class,
                                             folder=folder, original_channels=original_channels)
    else:
        from experiment_pipeline import Generate
        from .transfer_learning import _seeded
        with _seeded(seed):
            scenario = Generate(copy.deepcopy(physical), save=False)
        if not scenario_duration_complete(scenario, physical):
            raise RuntimeError('Generated scenario did not cover the requested duration.')
        scenario['experiment_seed'] = seed
    if physical['channel_freqs'] != params['channel_freqs']:
        if len(params['channel_freqs']) != 1:
            raise ValueError('A channel override requires exactly one channel.')
        for ap in scenario['APs']:
            ap.central_freq = params['channel_freqs'][channel]
    eligible = sorted(ap.ap_id for ap in scenario['APs'] if ap_channel(ap, params) == channel)
    if not eligible and prop:
        raise ValueError(f'No generated AP operates on channel {channel}')
    count = int(np.ceil(prop * len(eligible)))
    selected = tuple(eligible) if prop == 1 else tuple(sorted(map(int, np.random.default_rng(seed).permutation(eligible)[:count])))
    chosen = set(selected)
    scenario['simulation_params'] = copy.deepcopy(params)
    scenario['sr_agents'] = {ap_id: {'ap_id': ap_id, 'mdp_class': channel} for ap_id in selected}
    scenario['sr_decision_times_dict'] = {
        t: tuple(ap_id for ap_id in active if ap_id in chosen)
        for t, active in scenario['sr_decision_times_dict'].items()}
    scenario['sr_mdp_observation_counts'] = {channel: len(scenario['sr_aggregation_round_times']) if prop else 0}
    scenario['sr_ap_slot_observation_counts'] = {
        channel: sum(map(len, scenario['sr_decision_times_dict'].values()))}
    scenario['sr_participation'] = {
        'channel': channel, 'ap_prop': prop, 'selection_seed': int(seed),
        'eligible_ap_ids': tuple(eligible), 'selected_ap_ids': selected,
        'realized_ap_prop': count / len(eligible) if eligible else 0., 'count_rule': 'all eligible APs' if prop == 1 else 'ceil(AP_PROP * eligible AP count)',
        'background_cca_dbm': float(params['fixed_cca_dbm'])}
    scenario.update(experiment_target_class=tuple(target_class),
                    experiment_generation_signature=generation_signature(params, seed),
                    source_scenario_path=str((source_path or destination).resolve()), source_scenario_identity=identity)
    destination = save_scenario(scenario, destination)
    return scenario, retain_scenario(destination)


def reuse_single_channel_scenario(params, source_path, *, seed, target_class, folder):
    """Copy the saved deployment, changing only its channel and training settings."""
    source_path, folder = resolve_scenario_path(source_path), cache_directory(folder)
    if len(params['channel_freqs']) != 1:
        raise ValueError('Select exactly one channel for the retained deployment')
    with source_path.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    identity = {'source_sha256': source_hash, 'generation': generation_signature(params, seed),
                'target_class': list(target_class)}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f'from_experiment_1_{key}.pkl'
    if destination.is_file():
        with destination.open('rb') as stream:
            scenario = pickle.load(stream)
        if scenario.get('source_scenario_identity') != identity:
            raise ValueError('The derived scenario cache does not match its source')
        scenario['simulation_params'] = copy.deepcopy(params)
        return scenario, retain_scenario(destination)
    with source_path.open('rb') as stream:
        scenario = pickle.load(stream)
    if scenario.get('experiment_seed') != seed or not scenario_duration_complete(scenario, params):
        raise ValueError('Experiment 2 must retain Experiment 1\'s seed and complete duration')
    original = generation_signature(scenario['simulation_params'], seed)['parameters']
    requested = generation_signature(params, seed)['parameters']
    differences = [name for name in original.keys() | requested.keys()
                   if name != 'channel_freqs' and original.get(name) != requested.get(name)]
    if differences:
        raise ValueError(f'Retain Experiment 1 physical settings; differing fields: {differences}')
    channel, frequency = next(iter(params['channel_freqs'].items()))
    for ap in scenario['APs']:
        ap.central_freq = frequency
    scenario['simulation_params'] = copy.deepcopy(params)
    scenario['sr_agents'] = {ap.ap_id: {'ap_id': ap.ap_id, 'mdp_class': channel}
                             for ap in scenario['APs']}
    scenario['sr_mdp_observation_counts'] = {channel: len(scenario['sr_aggregation_round_times'])}
    scenario['sr_ap_slot_observation_counts'] = {
        channel: sum(len(ids) for ids in scenario['sr_decision_times_dict'].values())}
    scenario.update(experiment_target_class=tuple(target_class),
                    experiment_generation_signature=generation_signature(params, seed),
                    source_scenario_path=str(source_path.resolve()),
                    source_scenario_identity=identity)
    destination = save_scenario(scenario, destination)
    return scenario, retain_scenario(destination)
