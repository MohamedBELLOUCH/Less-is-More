"""Experiment 3: joint training with one constant threshold per MDP class."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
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
from .coexistence_scenario import single_class_fallback
from .coexistence_sr import CoexistenceSRController
from .paper_metrics import class_paper_metrics
from .transfer_learning import _seeded


def load_parameters(path, training_backend='python'):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    controls, seed = config.pop('experiment'), config.pop('seed')
    params = duration_parameters(config)
    params['channel_freqs'] = {int(k):v for k,v in params['channel_freqs'].items()}
    params['controller_capacity'] = tuple(params['controller_capacity'])
    params['area_sides'] = tuple(params['area_sides'])
    if training_backend not in ('python', 'ns3'):
        raise ValueError('Training backend must be python or ns3')
    params['radio_backend'] = training_backend
    validate_scenario_duration(params)
    validate_sr_parameters(params)
    radio_config_from_params(params)
    _validate_beta(params['beta'])
    classes = class_architectures(params)
    if any(classes.get(pair) != name for pair,name in [((3,3),'DQN'),((5,3),'DQA'),((8,3),'AQL')]):
        raise ValueError('Experiment 3 requires (3,3) DQN, (5,3) DQA and (8,3) AQL')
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
    """Four radars, four curves each; identical all-low/all-high arms are reused."""
    r_classes = tuple(class_architectures(params))
    channels = tuple(params['channel_freqs'])
    targets = [('RAPSOVA', (3,3)), ('RAPSOVA', (5,3)), ('RAPSOVA', (8,3)), ('SR', channels[0])]
    configs, radars, identities = {}, [], {}
    for framework, target in targets:
        radar = {'framework':framework, 'target':target, 'curves':[]}
        for isolated_high, others_high in ((False,False),(True,False),(False,True),(True,True)):
            r = {p: (controls['rapsova_high_multiplier']*p[0]*p[1] if
                     (isolated_high if framework=='RAPSOVA' and p==target else others_high)
                     else controls['low_threshold']) for p in r_classes}
            s = {ch: (controls['sr_high_threshold'] if
                     (isolated_high if framework=='SR' and ch==target else others_high)
                     else controls['low_threshold']) for ch in channels}
            identity = (tuple(r.items()),tuple(s.items()))
            if identity not in identities:
                name = f'config_{len(configs)+1:02d}'
                identities[identity] = name
                configs[name] = {'rapsova':r,'sr':s}
            radar['curves'].append({'config':identities[identity],
                'label':f'Isolated {"high" if isolated_high else "low"}; others {"high" if others_high else "low"}'})
        radars.append(radar)
    return configs, radars


class MultiClassSRController(CoexistenceSRController):
    def __init__(self, scenario, thresholds, *, options, seed):
        super().__init__(scenario, 0., options=options, seed=seed)
        self.schedule = SRThresholdSchedule(self.params, {c:[v] for c,v in thresholds.items()}, thresholds)

    def metrics_by_class(self, end):
        snapshots = self.snapshot()
        qdb = SimpleNamespace(QDB={(ch,):[[state,0.]] for ch,state in snapshots.items()})
        return {ch:class_paper_metrics({'qdb':qdb,'target_class':(ch,),
                    'history':self.paper_history,'training_end_time':end}) for ch in snapshots}


def prepare_training(scenario, params, seed, *, max_steps=None):
    """Fingerprint the shared immutable scenario once per batch, not once per arm."""
    if scenario['simulation_params'] != params:
        raise ValueError('Refresh scenario simulation_params before preparing training')
    times = decision_times(scenario, max_steps)
    count = next((i+1 for i in range(len(times)-1,-1,-1)
                  if is_grid_time(times[i],params['sr_time_step'])),0)
    if count < 2:
        raise ValueError('Training must contain a complete SR slot')
    times = times[:count]
    root = Path(__file__).resolve().parents[1]
    signature = training_signature(scenario,params,(3,3),threshold=0.,omega=0.,
        max_steps=count,fixed_cca_dbm=-82.,seed=seed,project_root=root,
        functions=(_train,run_configuration,single_class_fallback))
    sources = [*root.glob('experiment_analysis/coexistence*.py'),
               *root.glob('experiment_analysis/multiclass*.py')]
    signature['experiment3_sources'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if params['radio_backend']=='ns3':
        from ns3_backend.client import check_runtime, source_fingerprint
        signature['ns3_runtime'] = check_runtime(params)
        signature['ns3_sources'] = source_fingerprint()
    return {'scenario':scenario,'times':times,'signature':signature,'seed':seed}


def _train(batch, thresholds, options, progress):
    scenario, times, seed = batch['scenario'], batch['times'], batch['seed']
    params = scenario['simulation_params']
    sr = MultiClassSRController(scenario,thresholds['sr'],options=options,seed=seed)
    sr.end_time = float(times[-1])
    if params['radio_backend']=='ns3':
        result = simulate_mdp_classes(scenario,thresholds['rapsova'],horizon=len(times),
                    seed=seed,progress=progress,radio_controller=sr)
        sr.environment.session = None
    else:
        fallback = single_class_fallback(scenario,None,-82.)
        def before(t,stas,aps):
            sr.before_event(t,stas,aps)
            fallback(t,stas,aps)
        prepared = dict(scenario, Free_STAs={})
        values = simulate_collaboration(prepared,
            threshold_sequences={p:[v] for p,v in thresholds['rapsova'].items()},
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
    return result


def run_configuration(batch, thresholds, *, folder, sr_options, progress=True):
    params = batch['scenario']['simulation_params']
    # The batch is reused only within this cell; do not mutate its scenario between runs.
    devices = {'rapsova':str(resolve_device(params.get('training_device','cpu'))),
               'sr':str(resolve_device(sr_options.get('device','cpu')))}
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
