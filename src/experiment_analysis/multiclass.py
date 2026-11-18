"""Joint all-class training; constant thresholds or per-event threshold sequences."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from project_paths import PROJECT_ROOT, source_directory
from types import SimpleNamespace

import numpy as np

from architectures import class_architectures
from cluster_environment import _validate_beta
from experiment_cache import training_signature, load_or_train
from python_radio import radio_config_from_params
from response_timing import is_grid_time
from rl_common import resolve_device
from scenario_duration import duration_parameters, validate_scenario_duration
from simulation import decision_times, simulate_collaboration
from spatial_reuse_dqn.scheduling import validate_sr_parameters, SRThresholdSchedule
from ns3_backend.experiment import simulate_mdp_classes
from .coexistence import collect_rapsova_history, _progress_stage
from .coexistence_scenario import single_class_fallback, validate_ap_prop
from .coexistence_sr import CoexistenceSRController
from .paper_metrics import class_paper_metrics
from .transfer_learning import _seeded
from spatial_reuse_dqn.participation import sr_participation_enabled
from scenario_duration import simulation_prefix, training_duration_metadata


def load_parameters(path, training_backend='python', *, ap_prop=None):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls, seed = config.pop('experiment'), config.pop('seed')
    params = duration_parameters(config)
    params['channel_freqs'] = {int(k):v for k,v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    if ap_prop is not None:
        params['sr_ap_prop'] = validate_ap_prop(ap_prop)
    if 'sr_ap_prop' in params:
        params['sr_ap_prop'] = validate_ap_prop(params['sr_ap_prop'])
    if training_backend not in ('python', 'ns3'):
        raise ValueError('Training backend must be python or ns3')
    params['radio_backend'] = training_backend
    validate_scenario_duration(params)
    validate_sr_parameters(params)
    radio_config_from_params(params)
    _validate_beta(params['beta'])
    classes = class_architectures(params)
    if any(classes.get(pair) != name for pair,name in [((4,2),'DQN'),((5,3),'DQA'),((8,3),'AQL')]):
        raise ValueError('The all-class experiments require (4,2) DQN, (5,3) DQA and (8,3) AQL')
    if len(params['channel_freqs']) != 4 or not params.get('sr_enabled'):
        raise ValueError('Enable SR with four channel classes')
    if not np.isclose(params['time_step'], params['sr_time_step']):
        raise ValueError('Use a shared base/SR time step')
    if params.get('reward_mode') != 'shannon_demand_load_v1' or not params.get('coupled_radio'):
        raise ValueError('Joint training requires coupled radio and the Shannon reward')
    for key in ('low_threshold', 'rapsova_high_multiplier', 'sr_high_threshold'):
        value = controls[key]
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f'{key} must be finite')
    return params, seed, controls


def threshold_design(params, controls):
    """Equation 56: all-low, then one selected class high, for five unique runs."""
    r_classes = tuple(class_architectures(params))
    channels = tuple(params['channel_freqs'])
    targets = [('RAPSOVA', (4,2)), ('RAPSOVA', (5,3)), ('RAPSOVA', (8,3)), ('SR', 38)]
    if 38 not in channels:
        raise ValueError('The paper comparison requires SR channel 38')
    baseline = {'rapsova': dict.fromkeys(r_classes, controls['low_threshold']),
                'sr': dict.fromkeys(channels, controls['low_threshold'])}
    configs, radars = {'config_01': baseline}, []
    for index, (framework, target) in enumerate(targets, 2):
        name = f'config_{index:02d}'
        config = deepcopy(baseline)
        if framework == 'RAPSOVA':
            config['rapsova'][target] = controls['rapsova_high_multiplier'] * target[0] * target[1]
            label = f'Only {target} high'
        else:
            config['sr'][target] = controls['sr_high_threshold']
            label = f'Only channel {target} high'
        configs[name] = config
        radars.append({'framework': framework, 'target': target, 'curves': [
            {'config': 'config_01', 'label': 'All thresholds 0'}, {'config': name, 'label': label}]})
    return configs, radars


class MultiClassSRController(CoexistenceSRController):
    def __init__(self, scenario, thresholds, *, options, seed, sequences=None):
        super().__init__(scenario, 0., options=options, seed=seed)
        values = {c:[v] for c,v in thresholds.items()} if sequences is None else sequences
        self.schedule = SRThresholdSchedule(self.params, values, thresholds)

    def metrics_by_class(self, end):
        snapshots = self.snapshot()
        qdb = SimpleNamespace(QDB={(ch,):[[snapshots.get(ch, {}),0.]] for ch in self.channels})
        return {ch:class_paper_metrics({'qdb':qdb,'target_class':(ch,),
                    'history':self.paper_history,'training_end_time':end}) for ch in self.channels}


def prepare_training(scenario, params, seed, *, max_steps=None, simulation_duration=None):
    """Fingerprint the shared immutable scenario once per batch, not once per arm."""
    scenario = simulation_prefix(scenario, simulation_duration)
    if scenario['simulation_params'] != params:
        raise ValueError('Refresh scenario simulation_params before preparing training')
    if 'sr_ap_prop' in params:
        participation = scenario.get('sr_participation', {})
        if (participation.get('ap_prop') != params['sr_ap_prop']
                or set(participation.get('channels', ())) != set(params['channel_freqs'])
                or participation.get('background_cca_dbm') != params['fixed_cca_dbm']):
            raise ValueError('SR participation settings changed; rerun the scenario cell')
    times = decision_times(scenario, max_steps)
    count = next((i+1 for i in range(len(times)-1,-1,-1)
                  if is_grid_time(times[i],params['sr_time_step'])),0)
    if count < 2:
        raise ValueError('Training must contain a complete SR slot')
    times = times[:count]
    root = PROJECT_ROOT
    signature = training_signature(scenario,params,(3,3),threshold=0.,omega=0.,
        max_steps=count,fixed_cca_dbm=params.get('fixed_cca_dbm', -82.),seed=seed,project_root=root,
        functions=(_train,run_configuration,single_class_fallback))
    sources = [*source_directory(root, 'experiment_analysis').glob('coexistence*.py'),
               *source_directory(root, 'experiment_analysis').glob('multiclass*.py')]
    signature['experiment3_sources'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    signature.update(training_duration_metadata(scenario), training_end_time=float(times[-1]))
    if params['radio_backend']=='ns3':
        from ns3_backend.client import check_runtime, source_fingerprint
        signature['ns3_runtime'] = check_runtime(params)
        signature['ns3_sources'] = source_fingerprint()
    return {'scenario':scenario,'times':times,'signature':signature,'seed':seed}


def limit_training_batch(batch, simulation_duration=None):
    """Reuse a prepared scenario fingerprint while shortening its immutable timeline."""
    if simulation_duration is None:
        return batch
    scenario = simulation_prefix(batch['scenario'], simulation_duration)
    allowed = scenario['decision_times_dict']
    times = [t for t in batch['times'] if t in allowed]
    dt = scenario['simulation_params']['sr_time_step']
    boundary = next((t for t in reversed(times) if is_grid_time(t, dt)), 0.)
    times = [t for t in times if t <= boundary]
    if len(times) < 2 or boundary <= 0:
        raise ValueError('simulation_duration must contain a complete SR slot')
    signature = deepcopy(batch['signature'])
    signature.update(training_duration_metadata(scenario), training_steps=len(times), training_end_time=float(times[-1]))
    return dict(batch, scenario=scenario, times=times, signature=signature)


def _train(batch, thresholds, options, progress, *, sequences=None):
    scenario, times, seed = batch['scenario'], batch['times'], batch['seed']
    params = scenario['simulation_params']
    prepared = dict(scenario, simulation_params=deepcopy(params))
    prepared['simulation_params']['ns3']['cca_sensitivity_dbm'] = params.get('fixed_cca_dbm', -82.)
    sr_options = {} if sequences is None else {'sequences':sequences['sr']}
    sr = MultiClassSRController(prepared,thresholds['sr'],options=options,seed=seed, **sr_options)
    r_sequences = ({p:[v] for p,v in thresholds['rapsova'].items()}
                   if sequences is None else sequences['rapsova'])
    sr.end_time = float(times[-1])
    if params['radio_backend']=='ns3':
        result = simulate_mdp_classes(prepared,thresholds['rapsova'],horizon=len(times),
                    seed=seed,progress=progress,radio_controller=sr,
                    fixed_cca_dbm=params.get('fixed_cca_dbm', -82.),
                    threshold_sequences=None if sequences is None else r_sequences)
        sr.environment.session = None
    else:
        fallback = single_class_fallback(prepared,None,params.get('fixed_cca_dbm', -82.))
        def before(t,stas,aps):
            sr.before_event(t,stas,aps)
            fallback(t,stas,aps)
            sr.configure_thresholds(stas, aps)
        prepared['Free_STAs'] = {}
        values = simulate_collaboration(prepared,
            threshold_sequences=r_sequences,
            max_thresholds=thresholds['rapsova'],horizon=len(times),return_qdb=True,
            approximate=False,progress=progress,before_event_callback=before,
            event_callback=sr.after_event,record_quality_history=True)
        overhead,_,_,stas,aps,agents,_,_,qdb = values
        result = {'qdb':qdb,'history':collect_rapsova_history(agents,times,prepared),
            'STAs':stas,'APs':aps,'uploads':overhead,'training_steps':len(times),
            'training_end_time':float(times[-1]),'qdb_quality_history':qdb.quality_history}
    r_metrics = {p:class_paper_metrics(result,p) for p in thresholds['rapsova']}
    s_metrics = sr.metrics_by_class(result['training_end_time'])
    components = [*r_metrics.values(),*s_metrics.values()]
    result.update(simulation_parameters=deepcopy(params),thresholds=deepcopy(thresholds),seed=seed,
        rapsova_class_metrics=r_metrics,sr_class_metrics=s_metrics,
        total_overhead_bytes=sum(m['total_overhead_bytes'] for m in components),
        learning_performance=sum(m['learning_performance'] for m in components),
        sr_global_models=sr.snapshot(),sr_agent_config=sr.config,sr_cca_values=tuple(sr.actions.values),
        sr_federation_events=sr.federation_events,sr_reward_history=sr.reward_history,
        sr_paper_history=sr.paper_history)
    for framework, metrics in (('rapsova', r_metrics), ('sr', s_metrics)):
        result[f'{framework}_metrics'] = {field: sum(m[field] for m in metrics.values())
            for field in ('total_overhead_bytes', 'learning_performance', 'uploaded_updates')}
    result.update(rapsova_enabled=True, sr_enabled=sr.enabled, target_classes=tuple(thresholds['rapsova']),
                  initial_cca_dbm=sr.initial_cca_dbm)
    if 'sr_participation' in scenario:
        result['sr_participation'] = deepcopy(scenario['sr_participation'])
    if sequences is not None:
        result['threshold_sequences'] = deepcopy(sequences)
    result.update(training_duration_metadata(scenario))
    return result


def run_configuration(batch, thresholds, *, folder, sr_options, progress=True, simulation_duration=None):
    batch = limit_training_batch(batch, simulation_duration)
    params = batch['scenario']['simulation_params']
    # The batch is reused only within this cell; do not mutate its scenario between runs.
    devices = {'rapsova':str(resolve_device(params.get('training_device','cpu'))),
               'sr':str(resolve_device(sr_options.get('device','cpu'))) if sr_participation_enabled(batch['scenario']) else None}
    signature = deepcopy(batch['signature'])
    signature.update(thresholds={'rapsova':[[*p,v] for p,v in thresholds['rapsova'].items()],
                                 'sr':list(thresholds['sr'].items())},
                     sr_options=sr_options,training_devices=devices)
    def train():
        _progress_stage(progress,'Initializing models')
        with _seeded(batch['seed']):
            result = _train(batch,thresholds,sr_options,progress)
        result['training_devices'] = devices
        _progress_stage(progress,'Saving')
        return result
    _progress_stage(progress,'Checking cache')
    return load_or_train(signature,folder,train)
