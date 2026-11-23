"""One load-balancing class and one SR channel, with independent ablations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from project_paths import PROJECT_ROOT, source_directory

import numpy as np
import torch

from architectures import class_architectures
from cluster_environment import _validate_beta
from experiment_cache import training_signature, load_or_train
from scenario_duration import duration_parameters, validate_scenario_duration
from simulation import decision_times, simulate_collaboration
from response_timing import is_grid_time
from spatial_reuse_dqn.scheduling import validate_sr_parameters
from python_radio import radio_config_from_params
from rl_common import resolve_device
from ns3_backend.experiment import simulate_single_mdp_class, evaluate_policy
from ns3_backend.scenario import prepare_scenario
from .transfer_learning import _seeded
from .paper_metrics import class_paper_metrics, LEARNING_PERFORMANCE_DEFINITION
from .learning_performance import combine_learning_performance
from .coexistence_scenario import single_class_fallback, validate_ap_prop
from .coexistence_sr import CoexistenceSRController, FrozenPacketSR
from spatial_reuse_dqn.participation import sr_participation_enabled, sr_overhead_scale
from spatial_reuse_dqn.model_cache import cached_evaluation_view
from spatial_reuse_dqn.scheduling import ap_channel
from scenario_duration import simulation_prefix, training_duration_metadata


def load_parameters(path, training_backend='python', *, ap_prop=None):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls = config.pop('experiment')
    seed = config.pop('seed')
    target = tuple(config.pop('target_mdp_class'))
    params = duration_parameters(config)
    params['channel_freqs'] = {int(k):v for k,v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    if ap_prop is not None:
        params['sr_ap_prop'] = validate_ap_prop(ap_prop)
    if 'sr_ap_prop' in params:
        params['sr_ap_prop'] = validate_ap_prop(params['sr_ap_prop'])
    if training_backend not in ('python','ns3'):
        raise ValueError('TRAINING_BACKEND must be python or ns3')
    params['radio_backend'] = training_backend
    validate_scenario_duration(params)
    validate_sr_parameters(params)
    radio_config_from_params(params)
    _validate_beta(params['beta'])
    fixed_cca = params.get('fixed_cca_dbm', -82.)
    if isinstance(fixed_cca, bool) or not np.isfinite(fixed_cca) or not -110 <= fixed_cca <= -10:
        raise ValueError('fixed_cca_dbm must be a finite sensitivity between -110 and -10 dBm')
    selected_channel = params.get('sr_selected_channel', next(iter(params['channel_freqs'])))
    if selected_channel not in params['channel_freqs'] or target not in class_architectures(params):
        raise ValueError('Select an existing SR channel and a supported target MDP class')
    if params.get('reward_mode') != 'shannon_demand_load_v1' or not params.get('coupled_radio'):
        raise ValueError('Experiment 2 requires coupled radio and the Shannon training reward')
    if not np.isclose(params['time_step'], params['sr_time_step']):
        raise ValueError('Use the shared 0.01 s base/SR clock')
    for name in ('rapsova_thresholds','sr_thresholds'):
        values = controls[name]
        if len(values) != 2 or len(set(values)) != 2 or not np.isfinite(values).all():
            raise ValueError(f'{name} must contain two distinct finite thresholds')
    return params, seed, target, controls


def arm_key(rapsova_threshold, sr_threshold):
    return (None if rapsova_threshold is None else float(rapsova_threshold),
            None if sr_threshold is None else float(sr_threshold))


def collect_rapsova_history(agents, times, prepared):
    history = []
    instants_by_agent = {}
    for t in times:
        for key in prepared['decision_times_dict'][t]:
            instants_by_agent.setdefault(key, []).append(t)
    for key, agent in sorted(agents.items(), key=lambda item:(item[1].first_decision_time,item[0])):
        instants = instants_by_agent.get(key, [])
        if not instants:
            continue
        completed = np.asarray(agent.cumulative_rewards_history, float)
        history.append({'identifier':key, 'MDP_class':agent.MDP_class,
            'AP_ids':tuple(agent.controlled_aps),
            'scheduled_upload_time':agent.upload_instant,
            'scheduled_upload_reached':hasattr(agent,'upload_gate_passed'),
            'upload_gate_passed':getattr(agent,'upload_gate_passed',None),
            'upload_threshold':getattr(agent,'upload_threshold',None),
            'cumulative_rewards':completed, 'rewards':np.asarray(agent.rewards_history),
            'decision_times':np.asarray(instants),
            'Q_local':getattr(agent,'upload_local_quality',None),
            'Q_QDB_before_upload':getattr(agent,'upload_qdb_quality_before',None),
            'Q_QDB_after_upload':getattr(agent,'upload_qdb_quality_after',None)})
    return history


def _train_arm(scenario, target, r_threshold, s_threshold, options, seed, times, progress):
    _progress_stage(progress, 'Preparing controller schedules')
    params = scenario['simulation_params']
    prepared = dict(scenario)
    sr_enabled = s_threshold is not None and sr_participation_enabled(scenario)
    initial_cca = (options or {}).get('initial_cca_dbm', -82.) if sr_enabled else params.get('fixed_cca_dbm', -82.)
    options = dict(options or {}, initial_cca_dbm=initial_cca)
    prepared['simulation_params'] = deepcopy(params)
    prepared['simulation_params']['ns3']['cca_sensitivity_dbm'] = (
        params['fixed_cca_dbm'] if 'sr_participation' in scenario else initial_cca)
    prepared['subcontrollers_agents'] = {
        key:controller for key,controller in scenario['subcontrollers_agents'].items()
        if r_threshold is not None and controller.MDP_class == target}
    prepared['decision_times_dict'] = {t:[k for k in keys if k in prepared['subcontrollers_agents']]
                                       for t,keys in scenario['decision_times_dict'].items()}
    prepared['Free_STAs'] = {}
    _progress_stage(progress, 'Initializing SR models')
    sr = CoexistenceSRController(prepared, s_threshold or 0., enabled=sr_enabled,
                                 options=options, seed=seed)
    sr.end_time = float(times[-1])
    if params['radio_backend'] == 'ns3':
        _progress_stage(progress, 'Preparing ns-3 and RAPSOVA models')
        prepared = prepare_scenario(prepared, scenario['experiment_seed'])
        result = simulate_single_mdp_class(prepared, target, threshold=r_threshold or 0.,
            horizon=len(times), seed=seed, progress=progress, radio_controller=sr,
            fixed_cca_dbm=initial_cca)
        sr.environment.session = None
    else:
        _progress_stage(progress, 'Preparing RAPSOVA models')
        fallback = single_class_fallback(prepared, target, initial_cca)
        def before(t, stas, aps):
            sr.before_event(t, stas, aps)
            fallback(t, stas, aps)
            if s_threshold is not None and 'sr_participation' in scenario:
                sr.configure_thresholds(stas, aps)
        sequences = {pair:[r_threshold or 0.] for pair in class_architectures(params)}
        values = simulate_collaboration(prepared, threshold_sequences=sequences,
            max_thresholds={pair:r_threshold or 0. for pair in sequences},
            horizon=len(times), approximate=False, return_qdb=True, progress=progress,
            before_event_callback=before, event_callback=sr.after_event, record_quality_history=True)
        overhead, _, _, stas, aps, agents, _, _, qdb = values
        result = {'qdb':qdb, 'history':collect_rapsova_history(agents,times,prepared),
                  'target_class':target, 'STAs':stas, 'APs':aps, 'uploads':overhead,
                  'qdb_quality_history':qdb.quality_history[target],
                  'training_steps':len(times), 'training_end_time':float(times[-1])}
    _progress_stage(progress, 'Computing training metrics')
    r_metrics = class_paper_metrics(result)
    s_metrics = sr.paper_metrics(result['training_end_time'])
    result.update(rapsova_enabled=r_threshold is not None, sr_enabled=sr_enabled,
        threshold=float(r_threshold or 0.), thresholds=arm_key(r_threshold,s_threshold),
        simulation_parameters=deepcopy(params), seed=seed, initial_cca_dbm=float(initial_cca),
        fixed_cca_dbm=float(params.get('fixed_cca_dbm', -82.)),
        sr_global_models=sr.snapshot(), sr_agent_config=sr.config, sr_cca_values=tuple(sr.actions.values),
        sr_federation_events=sr.federation_events, sr_reward_history=sr.reward_history,
        sr_paper_history=sr.paper_history, rapsova_metrics=r_metrics, sr_metrics=s_metrics,
        total_overhead_bytes=r_metrics['total_overhead_bytes']+s_metrics['total_overhead_bytes'],
        **combine_learning_performance((r_metrics, s_metrics)),
        learning_performance_definition=LEARNING_PERFORMANCE_DEFINITION)
    if 'sr_participation' in scenario:
        result['sr_participation'] = deepcopy(scenario['sr_participation'])
    result.update(training_duration_metadata(scenario))
    return result


def _progress_stage(progress, message):
    """Optional preparation status for a notebook-owned iteration bar."""
    stage = getattr(progress, 'stage', None)
    if callable(stage):
        stage(message)


def run_arm(scenario, target, rapsova_threshold, sr_threshold, *, folder, seed=42,
            max_steps=None, sr_options=None, progress=True, simulation_duration=None):
    """Load an identical saved training run or jointly train only the active frameworks."""
    scenario = simulation_prefix(scenario, simulation_duration)
    if rapsova_threshold is None and sr_threshold is None:
        raise ValueError('At least one learning framework is required')
    if 'sr_ap_prop' in scenario['simulation_params']:
        participation = scenario.get('sr_participation', {})
        if (participation.get('ap_prop') != scenario['simulation_params']['sr_ap_prop']
                or participation.get('channel') != scenario['simulation_params']['sr_selected_channel']
                or participation.get('background_cca_dbm') != scenario['simulation_params']['fixed_cca_dbm']):
            raise ValueError('SR participation settings changed; rerun the scenario cell')
    for threshold in (rapsova_threshold,sr_threshold):
        if threshold is not None and (isinstance(threshold,bool) or not np.isfinite(threshold)):
            raise ValueError('Upload thresholds must be finite')
    # Fail before hashing/loading a large scenario if the requested device is unavailable.
    devices = {
        'rapsova': (str(resolve_device(scenario['simulation_params'].get('training_device', 'cpu')))
                    if rapsova_threshold is not None else None),
        'sr': (str(resolve_device((sr_options or {}).get('device', 'cpu')))
               if sr_threshold is not None and sr_participation_enabled(scenario) else None),
    }
    _progress_stage(progress, 'Preparing iteration schedule')
    times = decision_times(scenario,max_steps)
    dt = scenario['simulation_params']['sr_time_step']
    boundaries = [t for t in times if is_grid_time(t,dt)]
    if not boundaries or boundaries[-1] <= 0:
        raise ValueError('Training prefix must contain at least one complete SR slot')
    times = [t for t in times if t <= boundaries[-1]]
    root = PROJECT_ROOT
    _progress_stage(progress, 'Fingerprinting scenario for cache lookup')
    signature = training_signature(scenario,scenario['simulation_params'],target,
        threshold=rapsova_threshold or 0.,omega=0.,max_steps=len(times),
        fixed_cca_dbm=scenario['simulation_params'].get('fixed_cca_dbm', -82.),seed=seed,
        project_root=root,functions=(run_arm,_train_arm,single_class_fallback))
    signature['arm'] = arm_key(rapsova_threshold,sr_threshold)
    signature['sr_options'] = sr_options or {}
    signature['training_devices'] = devices
    signature['learning_performance_definition'] = LEARNING_PERFORMANCE_DEFINITION
    signature['coexistence_sources'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_directory(root, 'experiment_analysis').glob('coexistence*.py')}
    if scenario['simulation_params']['radio_backend'] == 'ns3':
        _progress_stage(progress, 'Checking ns-3 worker')
        from ns3_backend.client import check_runtime,source_fingerprint
        signature['ns3_runtime'] = check_runtime(scenario['simulation_params'])
        signature['ns3_sources'] = source_fingerprint()
    def train():
        _progress_stage(progress, 'Initializing training random generators')
        with _seeded(seed):
            result = _train_arm(scenario,tuple(target),rapsova_threshold,sr_threshold,
                                sr_options,seed,times,progress)
        result['training_devices'] = devices
        _progress_stage(progress, 'Saving trained models to cache')
        return result
    _progress_stage(progress, 'Checking/loading training cache')
    result = load_or_train(signature,folder,train)
    _progress_stage(progress, 'Loaded from cache' if result.get('training_cache_hit') else 'Completed')
    return result


def evaluate_arm(result, environment, params, *, duration=10., seed=1042, progress=True, sr_cache_dir=None):
    """Evaluate committed models together in one live ns-3 session."""
    if params.get('radio_backend') not in ('python', 'ns3'):
        raise ValueError('Evaluation radio_backend must be python or ns3')
    if isinstance(duration, bool) or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Evaluation duration must be finite and positive')
    if not is_grid_time(duration, params['sr_time_step']):
        raise ValueError('Evaluation duration must contain whole SR slots')
    if params['radio_backend'] == 'python':
        return evaluate_python_arm(result,environment,params,duration=duration,seed=seed,progress=progress,
                                   sr_cache_dir=sr_cache_dir)
    result, policy_source = cached_evaluation_view(result, params, cache_dir=sr_cache_dir)
    channel = 38 if policy_source is not None else next(iter(params['channel_freqs']))
    participants = ({a.ap_id for a in environment.aps if ap_channel(a, params) == 38}
                    if policy_source is not None else None)
    sr_policy = (FrozenPacketSR(result['sr_global_models'][channel], result['sr_agent_config'],
                               result['sr_cca_values'],params['sr_time_step'], ap_ids=participants,
                               fixed_cca_dbm=params.get('fixed_cca_dbm', -82.))
                 if policy_source is not None or sr_participation_enabled(result) else None)
    if sr_policy is None:
        params = deepcopy(params)
        params['ns3']['cca_sensitivity_dbm'] = params.get('fixed_cca_dbm', -82.)
    measured = evaluate_policy(environment,params,qdb=result['qdb'] if result['rapsova_enabled'] else None,
                           sr_policy=sr_policy,duration=duration,seed=seed,progress=progress,
                           name=str(result['thresholds']))
    if policy_source is not None:
        measured['sr_policy_source'] = policy_source
    return measured


def evaluate_python_arm(result, environment, params, *, duration, seed, progress, sr_cache_dir=None):
    """Coupled slotted evaluation; the default notebook evaluation remains ns-3."""
    from collections import defaultdict
    from network_evaluation import _frozen_agent
    from response_timing import regular_grid_times
    from spatial_reuse_dqn.network_environment import NetworkSREnvironment
    from ns3_backend.scenario import environment_scenario,demands_at,ns_time
    from tqdm.auto import tqdm
    result, policy_source = cached_evaluation_view(result, params, cache_dir=sr_cache_dir)
    env = deepcopy(environment)
    scenario = environment_scenario(env,params,seed)
    channel = 38 if policy_source is not None else next(iter(params['channel_freqs']))
    class RecordedRadio(NetworkSREnvironment):
        def demands(self,t,stas):
            return dict(zip([s.sta_id for s in stas],demands_at(scenario,[s.sta_id for s in stas],t)))
    radio = RecordedRadio(params,history_length=result['sr_agent_config'].observation_dim,seed=seed,
                            downlink_fraction=params['ns3']['downlink_fraction'])
    measurements = list(regular_grid_times(0.,duration,env.time_step))
    responses = list(regular_grid_times(0.,duration,env.response_time if result['rapsova_enabled'] else env.time_step))
    stamps = sorted({ns_time(t) for t in [*measurements,*responses,duration]})
    measurement_stamps,decision_stamps = set(map(ns_time,measurements)),set(map(ns_time,responses))
    capacities,fairness,rates,actions,delivered,loads = [],[],[],[],[],[]
    with _seeded(seed),torch.no_grad():
        agent = _frozen_agent(env,tuple(result['target_class']),result['qdb']) if result['rapsova_enabled'] else None
        frozen_sr = (FrozenPacketSR(result['sr_global_models'][channel],result['sr_agent_config'],
                                   result['sr_cca_values']) if policy_source is not None or sr_participation_enabled(result) else None)
        visits,thresholds,pending = defaultdict(int),{},None
        previous_fixed = set()
        for stamp in tqdm(stamps,desc='Frozen coupled Python evaluation',disable=not progress):
            t = stamp/1e9
            if pending is not None and stamp >= pending[0]:
                row = pending[1]
                for sta in env.stas:
                    sta.python_interference_mw = row['link_interference_mw'].get(sta.sta_id,{})
                pending = None
            demands = demands_at(scenario,[s.sta_id for s in env.stas],t)
            if stamp in decision_stamps:
                if agent is None:
                    association = env.get_max_rssi_association_matrix(t)
                    action = int(sum(int(a)*env.num_aps**i for i,a in enumerate(association.argmax(axis=1))))
                else:
                    state = env._get_state(t,required_rates=demands)
                    action = (int(agent._search(agent._state_tensor(state))[0].item()) if agent.architecture=='AQL'
                              else agent.select_action(state,exploration=False))
                env.set_action(action,t)
            if stamp in measurement_stamps:
                capacities.append(env.get_theoretical_throughputs(t));rates.append(demands);actions.append(action)
                ap_loads = env.connection_matrix.T @ demands
                loads.append(ap_loads)
                fairness.append(float(ap_loads.sum()**2/(env.num_aps*np.square(ap_loads).sum())) if ap_loads.any() else 1.)
                if frozen_sr is not None:
                    if policy_source is not None:
                        participants = {ap.ap_id for ap in env.aps if ap_channel(ap, params) == 38}
                        from .coexistence_sr import apply_fixed_background
                        previous_fixed = apply_fixed_background(thresholds, env.stas, env.aps, participants,
                                                               params['fixed_cca_dbm'], previous_fixed)
                    for ap in env.aps:
                        if policy_source is not None and ap.ap_id not in participants:
                            continue
                        devices = [('ap',ap.ap_id)]+[('sta',s.sta_id) for s in env.stas if s.connected_ap is ap]
                        key = devices[visits[ap.ap_id] % len(devices)];visits[ap.ap_id] += 1
                        selected = frozen_sr.agent.select_action(radio.observation(key),explore=False)
                        thresholds[key] = result['sr_cca_values'][selected]
                row = radio.step(t,env.stas,env.aps,thresholds,
                    initial_cca_dbm=result['initial_cca_dbm'] if frozen_sr is not None else params.get('fixed_cca_dbm', -82.))
                delivered.append([row['sta_rates_mbps'][s.sta_id] for s in env.stas])
                pending = (ns_time(t+env.time_step),row)
    return {'window_mean_throughput_mbps':float(np.mean(capacities)),
        'mean_jain_index':float(np.mean(fairness)), 'evaluation_times':np.asarray(measurements),
        'evaluation_required_rates_mbps':np.asarray(rates), 'evaluation_actions':np.asarray(actions),
        'evaluation_sta_throughputs_mbps':np.asarray(capacities), 'evaluation_jain_indices':np.asarray(fairness),
        'evaluation_ap_demand_loads_mbps':np.asarray(loads), 'radio_backend':'python',
        'evaluation_start_time':0., 'evaluation_end_time':duration, 'sr_policy_source':policy_source,
        'packet_delivery':{'mean_delivered_throughput_per_sta_mbps':float(np.mean(delivered)),
                           'sta_delivered_throughputs_mbps':np.asarray(delivered),
                           'radio_backend':'python', 'delivery_model':'slotted_approximation'}}


def metric_row(result, measured):
    prop = validate_ap_prop(result.get('sr_participation', {}).get('ap_prop', 1.))
    overhead = (result['rapsova_metrics']['total_overhead_bytes']
                + result['sr_metrics']['total_overhead_bytes'] * sr_overhead_scale(prop))
    return {'Overhead (bytes)':overhead,
            'Learning performance':result['learning_performance'],
            'Shannon throughput (Mbps/STA)':measured['window_mean_throughput_mbps'],
            'Jain fairness':measured['mean_jain_index'],
            'Delivered throughput (Mbps/STA)':measured['packet_delivery']['mean_delivered_throughput_per_sta_mbps']}
