"""Retain a deployment, extend controller capacity, and sample SR clients by channel."""
from bisect import bisect_right
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scenario_cache import cache_directory, resolve_scenario_path, latest_scenario_path, retain_scenario, save_scenario

from scenario_generation import build_scenario_from_nodes
from spatial_reuse_dqn.scheduling import ap_channel
from .coexistence_scenario import generation_signature, validate_ap_prop, scenario_duration_complete
from .transfer_learning import _seeded


class _IncompatibleSourceScenario(ValueError):
    """The source deployment cannot represent the requested physical settings."""


def sample_sr_clients(scenario, prop, seed, background_cca_dbm, *, require_all_channels=True):
    """Return a shallow scenario view with a fixed-size random sample per channel."""
    prop = validate_ap_prop(prop)
    params = scenario['simulation_params']
    channels = tuple(params['channel_freqs'])
    by_channel, metadata = {}, {}
    for channel in channels:
        eligible = tuple(sorted(ap.ap_id for ap in scenario['APs'] if ap_channel(ap, params) == channel))
        if not eligible and prop and require_all_channels:
            raise ValueError(f'No generated AP operates on SR channel {channel}')
        count = int(np.ceil(prop * len(eligible)))
        selected = tuple(eligible) if prop == 1 else tuple(sorted(map(int, np.random.default_rng(seed).permutation(eligible)[:count])))
        by_channel[channel] = {'eligible_ap_ids': eligible, 'selected_ap_ids': selected,
                               'realized_ap_prop': count / len(eligible) if eligible else 0.}
        metadata.update({i: {'ap_id': i, 'mdp_class': channel} for i in selected})
    assignments = {t: tuple(i for i in active if i in metadata)
                   for t, active in scenario['sr_decision_times_dict'].items()}
    sampled = dict(scenario, sr_agents=metadata, sr_decision_times_dict=assignments)
    sampled['sr_mdp_observation_counts'] = {
        ch: len(scenario['sr_aggregation_round_times']) if prop else 0 for ch in channels}
    sampled['sr_ap_slot_observation_counts'] = {
        ch: sum(metadata[i]['mdp_class'] == ch for ids in assignments.values() for i in ids)
        for ch in channels}
    sampled['sr_participation'] = {
        'channels': channels, 'ap_prop': prop, 'selection_seed': int(seed), 'by_channel': by_channel,
        'eligible_ap_ids': tuple(sorted(i for row in by_channel.values() for i in row['eligible_ap_ids'])),
        'selected_ap_ids': tuple(sorted(metadata)), 'count_rule': 'all eligible APs' if prop == 1 else 'ceil(AP_PROP * eligible AP count) per channel',
        'background_cca_dbm': float(background_cca_dbm)}
    return sampled


def load_or_generate_multiclass_scenario(params, source_path=None, *, seed, folder):
    """Reuse a compatible deployment, or generate one with the requested settings."""
    from experiment_pipeline import Generate

    prop = validate_ap_prop(params['sr_ap_prop'])
    folder = cache_directory(folder)
    signature = generation_signature(params, seed)
    latest = latest_scenario_path(folder)
    if latest is not None:
        try:
            with latest.open('rb') as stream:
                cached = pickle.load(stream)
        except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError,
                ValueError, TypeError) as error:
            print(f'Cannot load the scenario cache ({type(error).__name__}); checking the source.')
            cached = None
        if isinstance(cached, dict):
            participation = cached.get('sr_participation', {})
            if (cached.get('experiment_generation_signature') == signature
                    and generation_signature(cached.get('simulation_params', {}),
                                             cached.get('experiment_seed')) == signature
                    and scenario_duration_complete(cached, params)
                    and participation.get('ap_prop') == prop
                    and participation.get('selection_seed') == int(seed)
                    and participation.get('background_cca_dbm') == float(params['fixed_cca_dbm'])):
                cached['simulation_params'] = deepcopy(params)
                print('Loaded compatible scenario:', latest)
                return cached, retain_scenario(latest)
    if source_path is not None:
        try:
            return retained_multiclass_scenario(params, source_path, seed=seed, folder=folder)
        except (_IncompatibleSourceScenario, FileNotFoundError) as error:
            print(f'Source scenario is unavailable or incompatible: {error}')

    print('Generating a new scenario with the current experiment settings.')
    with _seeded(seed):
        scenario = Generate(deepcopy(params), save=False)
    if not scenario_duration_complete(scenario, params):
        raise RuntimeError('Generated scenario did not cover the requested duration; it was not cached.')
    scenario.update(experiment_seed=seed, experiment_generation_signature=signature)
    scenario = sample_sr_clients(scenario, prop, seed, params['fixed_cca_dbm'])
    destination = save_scenario(scenario, folder / 'latest.pkl')
    print('Generated and saved scenario:', destination)
    return scenario, destination


def retained_multiclass_scenario(params, source_path, *, seed, folder):
    """Reuse physical events and AP partitions; rebuild only the controller schedules."""
    prop = validate_ap_prop(params['sr_ap_prop'])
    source_path, folder = resolve_scenario_path(source_path), cache_directory(folder)
    with source_path.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    identity = {'protocol': 'retained_multiclass_v1', 'source_sha256': source_hash,
                'generation': generation_signature(params, seed)}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    latest = latest_scenario_path(folder)
    if latest is not None:
        with latest.open('rb') as stream:
            cached = pickle.load(stream)
        participation = cached.get('sr_participation', {})
        if (cached.get('source_scenario_identity') == identity
                and participation.get('ap_prop') == prop
                and participation.get('selection_seed') == int(seed)
                and participation.get('background_cca_dbm') == float(params['fixed_cca_dbm'])):
            cached['simulation_params'] = deepcopy(params)
            return cached, retain_scenario(latest)
    physical_path = folder / f'retained_{key}.pkl'
    if physical_path.is_file():
        with physical_path.open('rb') as stream:
            scenario = pickle.load(stream)
        if scenario.get('source_scenario_identity') != identity:
            raise ValueError('The retained deployment cache does not match the source')
    else:
        with source_path.open('rb') as stream:
            source = pickle.load(stream)
        if source.get('experiment_seed') != seed or not scenario_duration_complete(source, params):
            raise _IncompatibleSourceScenario('Retain the source deployment seed and duration')
        original = generation_signature(source['simulation_params'], seed)['parameters']
        requested = generation_signature(params, seed)['parameters']
        differences = [k for k in original.keys() | requested.keys()
                       if k != 'controller_capacity' and original.get(k) != requested.get(k)]
        if differences or original['controller_capacity'][1] != requested['controller_capacity'][1]:
            raise _IncompatibleSourceScenario(
                f'Retain physical settings and AP cluster capacity; differences: {differences}')
        original_times = sorted(source['decision_times_dict'])
        histories = {ap.ap_id: (sorted(ap.cluster_membership_history), dict(ap.cluster_membership_history))
                     for ap in source['APs']}
        def retained_partitions(active_aps, t):
            event = bisect_right(original_times, t) - 1
            groups = {}
            for ap in active_aps:
                indices, labels = histories[ap.ap_id]
                index = bisect_right(indices, event) - 1
                if index < 0:
                    raise ValueError('Missing source AP partition history')
                groups.setdefault(labels[indices[index]], []).append(ap)
            return [groups[label] for label in sorted(groups)]
        for ap in source['APs']:
            ap.cluster_membership_history, ap.connected_stas, ap.load = {}, [], 0
        for sta in source['STAs']:
            sta.connected_ap, sta.closest_AP, sta.association_history = None, None, []
        with _seeded(seed):
            scenario = build_scenario_from_nodes(source['STAs'], source['APs'], deepcopy(params),
                mobility_field=source.get('mobility_field'), partition_function=retained_partitions)
        if 'ns3_demand_history' in source:
            scenario['ns3_demand_history'] = source['ns3_demand_history']
        scenario.update(experiment_seed=seed, experiment_generation_signature=generation_signature(params, seed),
                        source_scenario_identity=identity, source_scenario_path=str(source_path.resolve()))
    scenario['simulation_params'] = deepcopy(params)
    sampled = sample_sr_clients(scenario, prop, seed, params['fixed_cca_dbm'])
    sample_key = hashlib.sha256(json.dumps(sampled['sr_participation'], sort_keys=True).encode()).hexdigest()
    destination = folder / f'sampled_{key}_{sample_key}.pkl'
    destination = save_scenario(sampled, destination)
    return sampled, destination
