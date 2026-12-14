"""Read Experiment 1's saved controls without executing notebook cells."""
import ast
import json
from pathlib import Path

from architectures import class_architectures
from threshold_sequences import maximum_threshold
from ap_activation import validate_ap_means
from sta_arrivals import validate_sta_means
from cluster_environment import _validate_beta
from python_radio import radio_config_from_params
from scenario_duration import duration_parameters, validate_scenario_duration
from spatial_reuse_dqn.scheduling import validate_sr_parameters


def load_experiment1_settings(project_root):
    root = Path(project_root)
    notebook = root / 'Experiment 1' / 'Experiment_1.ipynb'
    params = json.loads((root / 'Experiment 1' / 'simulation_parameters.json').read_text(encoding='utf-8'))
    required = {'TRAINING_BACKEND', 'THRESHOLD_1', 'THRESHOLD_2', 'OMEGA',
                'MAX_STEPS', 'FIXED_CCA_DBM', 'TRAINING_SEED'}
    controls = {}
    for cell in json.loads(notebook.read_text(encoding='utf-8'))['cells']:
        if cell.get('id') not in ('exp1-backend-choice', 'exp1-training-controls'):
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in required:
                        if (target.id == 'THRESHOLD_2' and
                                ast.unparse(node.value) == 'maximum_threshold(TARGET_MDP_CLASS)'):
                            controls[target.id] = maximum_threshold(tuple(params['target_mdp_class']))
                            continue
                        try:
                            controls[target.id] = ast.literal_eval(node.value)
                        except ValueError as error:
                            raise ValueError(f'Experiment 1 control {target.id} must be a literal '
                                             'value to inherit it without executing the notebook') from error
    if controls.keys() != required:
        raise ValueError(f'Missing saved Experiment 1 controls: {required - controls.keys()}')
    params['radio_backend'] = controls['TRAINING_BACKEND']
    if params['radio_backend'] not in ('python', 'ns3'):
        raise ValueError('Experiment 1 TRAINING_BACKEND must be python or ns3')
    radio_config_from_params(params)
    seed, target = params.pop('seed'), tuple(params.pop('target_mdp_class'))
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('Experiment 1 seed must be an integer in [0, 2**32)')
    params = duration_parameters(params)
    params['channel_freqs'] = {int(k): v for k, v in params['channel_freqs'].items()}
    for field in ('area_sides', 'controller_capacity'):
        params[field] = tuple(params[field])
    validate_scenario_duration(params)
    validate_sr_parameters(params)
    validate_sta_means(params['alpha_4'], params['alpha_5'])
    validate_ap_means(params['alpha_2'], params['alpha_3'])
    if target not in class_architectures(params):
        raise ValueError('Experiment 1 target class must fit controller_capacity')
    params['beta'] = _validate_beta(params['beta'])
    options = {
        'target_class': list(target), 'scenario_duration_seconds': params['simulation_time_horizon'],
        'scenario_seed': seed,
        'training_seeds': [seed if controls['TRAINING_SEED'] is None else controls['TRAINING_SEED']],
        'thresholds': [controls['THRESHOLD_1'], controls['THRESHOLD_2']],
        'omega': controls['OMEGA'], 'max_steps': controls['MAX_STEPS'],
        'fixed_cca_dbm': controls['FIXED_CCA_DBM'], 'training_backend': controls['TRAINING_BACKEND'],
    }
    return params, options
