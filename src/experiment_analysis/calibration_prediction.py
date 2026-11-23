"""Recover Xi from independent Predict reward realizations for Experiment 5 TEST."""
from pathlib import Path
import pickle

import joblib
import numpy as np
from tqdm.auto import tqdm

from experiment_pipeline import Predict
from model_calibration.fitting import ConstantRewardsError, fit_ou, regress_calibration
from model_calibration.prediction_limits import test_reward_bounds, limit_audit, record_limits
from model_free.settings import atomic_pickle


def _recover_class(setup, params, target, target_index, oracle, bounds, folder):
    """Use generated rewards, OU maximum likelihood, then the existing Xi regression."""
    settings = params['calibration']
    identity = dict(protocol='predict_calibration_v1', setup=setup, target=target,
                    parameters=params, reward_bounds=bounds)
    signature = joblib.hash(identity, hash_name='sha1')
    destination = Path(folder) / signature
    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / 'result.pkl'
    checkpoint_path = destination / 'checkpoint.pkl'
    if result_path.is_file():
        with result_path.open('rb') as stream:
            saved = pickle.load(stream)
        if saved['signature'] != signature:
            raise ValueError('Mismatched TEST calibration cache')
        return saved['result']
    if checkpoint_path.is_file():
        with checkpoint_path.open('rb') as stream:
            checkpoint = pickle.load(stream)
        if checkpoint['signature'] != signature:
            raise ValueError('Mismatched TEST calibration checkpoint')
    else:
        checkpoint = dict(signature=signature, identity=identity, realizations={},
                          prediction_reward_limits=limit_audit(bounds))
    is_rapsova = isinstance(target, tuple)
    clients = 1 if is_rapsova else params['controller_capacity'][1]
    options = {} if bounds is None else {'reward_bounds': bounds}
    for breadth in range(settings['beta_1']):
        previous_max = previous_mean = 0.
        for depth in range(settings['beta_2']):
            key = breadth, depth
            if key not in checkpoint['realizations']:
                # Grid points share calibration prefixes; evaluation uses separate streams.
                root = [setup['controls']['calibration_seed'], 21, target_index, breadth, depth]
                episode_seed = int(np.random.SeedSequence([*root, 0]).generate_state(1)[0])
                forecast_seed = int(np.random.SeedSequence([*root, 1]).generate_state(1)[0])
                episodes = (int(np.random.default_rng(episode_seed).integers(
                    settings['beta_3'], settings['beta_4'] + 1)) if is_rapsova
                    else settings['Q'] // settings['episode_length'])
                features = [previous_max, previous_mean, params['alpha_1'], params['alpha_7']]
                forecast = Predict(oracle, features, episodes, n_paths=clients,
                                   seed=forecast_seed, protocol='rewards', **options)
                rewards = np.asarray(forecast['paths'], dtype=float)
                record_limits(checkpoint['prediction_reward_limits'], forecast,
                              breadth=breadth + 1, depth=depth + 1, features=features)
                checkpoint['realizations'][key] = dict(
                    X=features, episode_rewards=rewards, episodes=episodes, seed=forecast_seed,
                    ou_fits={}, exclusions={})
                atomic_pickle(checkpoint_path, checkpoint)
            row = checkpoint['realizations'][key]
            for client, rewards in enumerate(row['episode_rewards']):
                if client in row['ou_fits'] or client in row['exclusions']:
                    continue
                try:
                    row['ou_fits'][client] = fit_ou(rewards, settings.get('ou'))
                except ConstantRewardsError:
                    if is_rapsova:
                        raise
                    row['exclusions'][client] = dict(
                        reason='constant_episode_rewards', samples=len(rewards),
                        minimum_reward=float(rewards.min()), maximum_reward=float(rewards.max()))
                atomic_pickle(checkpoint_path, checkpoint)
            previous_max = max(previous_max, float(row['episode_rewards'].max()))
            previous_mean = float(row['episode_rewards'].mean())
    features, targets, row_ids, excluded_rows = [], [], [], []
    for (breadth, depth), row in sorted(checkpoint['realizations'].items()):
        for client, fit in sorted(row['ou_fits'].items()):
            features.append(row['X'])
            targets.append([*fit['log_parameters'], float(row['episode_rewards'][client, 0])])
            row_ids.append((breadth, depth, client))
        for client, reason in row['exclusions'].items():
            excluded_rows.append(dict(breadth=breadth, depth=depth, client=client, **reason))
    fitted = regress_calibration(features, targets)
    np.savez_compressed(destination / 'calibration.npz',
        **{name: fitted[name] for name in ('Xi', 'Sigma', 'X', 'Y', 'residuals')},
        row_ids=np.asarray(row_ids, dtype=int))
    for name in ('Xi', 'Sigma'):
        np.savetxt(destination / f'{name}.csv', fitted[name], delimiter=',',
                   header=','.join(fitted['target_names']), comments='')
    result = dict(Xi=fitted['Xi'], Sigma=fitted['Sigma'], status='complete', error='',
                  output_directory=str(destination), checkpoint_path=str(checkpoint_path),
                  diagnostics=fitted['diagnostics'], excluded_rows=excluded_rows,
                  prediction_reward_limits=checkpoint['prediction_reward_limits'],
                  data_source='Predict realizations; OU MLE followed by Xi regression',
                  source_matrix_path=setup['test']['matrix_path'],
                  source_matrix_sha256=setup['test']['matrix_sha256'], regression_noise=False)
    atomic_pickle(result_path, dict(signature=signature, result=result))
    return result


def calibrate_grid_from_predictions(setup, folder, *, reference_scenario=None, progress=True):
    """Recover only the displayed classes; depth 1 remains unidentified."""
    from .calibration_error import CALIBRATION_CLASSES, calibration_parameters, setup_digest
    from model_calibration.results_registry import class_key

    folder = Path(folder)
    controls = setup['controls']
    bounds = {}
    if setup['test']['bound_rewards']:
        if reference_scenario is None:
            raise ValueError('Supply a generated scenario to derive TEST calibration reward bounds')
        bounds = test_reward_bounds(reference_scenario, CALIBRATION_CLASSES, controls['sr_options'],
            rapsova_episode_length=setup['calibration']['rapsova']['episode_length'])
    jobs = [(breadth, depth, target) for breadth in controls['breadths']
            for depth in controls['depths'] for target in CALIBRATION_CLASSES]
    grid = {(breadth, depth): {} for breadth in controls['breadths'] for depth in controls['depths']}
    for breadth, depth, target in tqdm(jobs, desc='Recover Xi from Predict', unit='model', disable=not progress):
        framework = 'rapsova' if isinstance(target, tuple) else 'sr'
        if depth == 1:
            fit = dict(status='invalid', error=(
                'Depth 1 has zero previous-reward features; Xi history coefficients are not identifiable. '
                'Shown as N/A and excluded from model selection.'))
        elif framework == 'sr' and setup['parameters']['sr_ap_prop'] == 0:
            fit = dict(status='SR disabled', error='')
        else:
            params = calibration_parameters(setup, framework, target, breadth, depth)
            try:
                fit = _recover_class(setup, params, target, CALIBRATION_CLASSES.index(target),
                    setup['test']['matrices'][class_key(target)], bounds.get(target), folder / framework)
            except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
                fit = dict(status='calibration failed', error=str(error), data_source='Predict realizations')
        grid[breadth, depth][target] = fit
        atomic_pickle(folder / f'grid_{setup_digest(setup)}.pkl', grid)
    return grid
