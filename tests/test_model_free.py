"""Small Xi fixtures and mathematical contracts; no experiment is launched."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from model_free.bandits import ClassBandits, FixedSequences
from model_free.event_metrics import EventMetrics
from model_free.evaluation import XiOracle, recommended_sequences, rts_hypervolume
from model_free import experiment
from model_free.experiment import chronological_snapshots, bo_candidates
from model_free.settings import load_settings, cached_call, reward_bounds
from model_free.xi_environment import XiEnvironment, sr_parameters
from model_calibration import diagnostic, sr_diagnostic, sr
from model_calibration.threshold_space import ThresholdSpace
from test_surrogate_objective import rap_inputs, multi_sr_inputs
from test_sr_calibration_diagnostic import constant_ou

ROOT = Path(__file__).resolve().parents[1]
PARAMS, OPTIONS = load_settings(ROOT/'Experiment 7/simulation_parameters.json')
SETTINGS = OPTIONS['bandit']


class BanditTests(unittest.TestCase):
    def test_delayed_credit_independent_agents_and_run_boundaries(self):
        for algorithm in ('UCB', 'KG'):
            with self.subTest(algorithm=algorithm):
                keys = {(5, 3): 3, '38': 3}
                policy = ClassBandits(algorithm, keys, dict.fromkeys(keys, [100., 2.]), SETTINGS)
                policy.begin_scenario()
                self.assertEqual(policy.select((5, 3), 1., None), 0.)
                self.assertEqual(policy.agents[(5, 3)].n, 0)
                policy.observe_upload((5, 3), 50.)
                policy.select('38', 1., None)
                policy.observe_upload('38', 10.)
                policy.select((5, 3), 2., .8)
                np.testing.assert_allclose(policy.history[-1]['reward'], [-50., .8])
                np.testing.assert_allclose(policy.history[-1]['normalized_cost'], [.5, .6])
                self.assertEqual(policy.agents['38'].n, 0)
                policy.observe_upload((5, 3), 40.)
                policy.begin_scenario()
                policy.select((5, 3), 0., None)
                self.assertEqual(policy.agents[(5, 3)].n, 1)  # no cross-scenario credit
                policy.observe_upload((5, 3), 0.)
                self.assertEqual(policy.select((5, 3), 1., 1.), 900.)
                policy.observe_upload((5, 3), 0.)
                self.assertEqual(policy.counts[(5, 3)], 3)
                self.assertEqual(policy.agents[(5, 3)].n, 1)  # no invented terminal feedback

    def test_agent_runs_past_kg_warmup_with_finite_feedback(self):
        for algorithm in ('UCB', 'KG'):
            policy = ClassBandits(algorithm, {'38': 45}, {'38': [100., 1.]}, SETTINGS)
            policy.begin_scenario()
            for event in range(45):
                threshold = policy.select('38', event, .5+.1*np.sin(event))
                self.assertIn(threshold, np.asarray(SETTINGS['arms'])*10)
                policy.observe_upload('38', float(event % 2)*100.)
            self.assertEqual(policy.agents['38'].n, 44)
            self.assertTrue(len(policy.recommendations()['38']))

    def test_chronological_checkpoints_do_not_leak_later_class_updates(self):
        result = {'event_counts': {'38': 2, (5, 3): 2}, 'selection_history': []}
        for key, times in [('38', [1., 3.]), ((5, 3), [2., 3.])]:
            for i, t in enumerate(times):
                result['selection_history'].append(dict(class_=key))
                result['selection_history'][-1] = {'class': key, 'time': t, 'scenario_index': 0,
                    'event_count': i+1, 'feedback_count': i, 'recommended_arms': np.array([i])}
        snapshots = chronological_snapshots(result, 4)
        self.assertEqual(snapshots[0]['iteration'], 0)
        self.assertEqual(snapshots[1]['iteration'], 1)
        self.assertEqual(len(snapshots[1]['recommended_arms'][(5, 3)]), 0)
        self.assertEqual(snapshots[3]['iteration'], 4)  # tied time=3 commits together


class XiIntegrationTests(unittest.TestCase):
    def test_json_sr_validation_and_model_payload_bounds(self):
        parameters = sr_parameters(PARAMS, OPTIONS)
        sr.validate_parameters(parameters)
        bounds, payloads = reward_bounds({}, PARAMS, OPTIONS)
        self.assertEqual(len(bounds), 18)
        self.assertGreater(payloads[(8, 3)], payloads[(5, 3)])
        for value in bounds.values():
            self.assertTrue(np.all(value > 0))

    def test_fixed_online_rapsova_matches_offline_scaled_thresholds(self):
        scenario, horizons, sequences, matrices = rap_inputs()
        sequences[(5, 3)] = np.array([.25, .5])
        engine = XiEnvironment(scenario, horizons, {}, SETTINGS['threshold_scaling'], seed=23)
        fixed = FixedSequences(sequences, SETTINGS['threshold_scaling'])
        with patch.object(diagnostic, 'simulate_single_mdp_class', side_effect=AssertionError('No training')):
            online = engine.train_policy(fixed, matrices)
            offline = engine.objective(sequences, matrices)
        summed = [sum(m['total_overhead_bytes'] for m in online['metrics'].values()),
                  -sum(m['learning_performance'] for m in online['metrics'].values())]
        np.testing.assert_allclose(summed, offline)
        self.assertFalse(online['failures'])
        converted, _ = engine._inputs(sequences, matrices)
        np.testing.assert_allclose(converted['(5, 3)'], [56.25, 112.5])

    def test_sr_online_callbacks_match_offline_metrics_and_no_real_training(self):
        scenario, horizons, sequences, matrices, params = multi_sr_inputs()
        sequences['38'] = np.array([0., .2])
        engine = XiEnvironment(scenario, horizons, params, SETTINGS['threshold_scaling'], seed=23)
        with patch.object(sr_diagnostic, 'simulate_rewards_from_xi', side_effect=constant_ou), \
             patch.object(sr_diagnostic, 'run_real', side_effect=AssertionError('No training')):
            online = engine.train_policy(FixedSequences(sequences, SETTINGS['threshold_scaling']), matrices)
            offline = engine.objective(sequences, matrices)
        np.testing.assert_allclose(offline, [sum(m['total_overhead_bytes'] for m in online['metrics'].values()),
                                            -sum(m['learning_performance'] for m in online['metrics'].values())])
        self.assertEqual(online['metrics']['38']['triggering_events'], 2)

    def test_empty_round_resets_learning_reference(self):
        metrics, weights = EventMetrics(), {'w': np.ones(2)}
        self.assertIsNone(metrics.before('38', 1., [np.array([3., 4.])], weights))
        self.assertEqual(metrics.after('38', [True]), 24)
        self.assertEqual(metrics.before('38', 2., [], weights), 0.)
        metrics.after('38', [])
        self.assertEqual(metrics.before('38', 3., [np.array([4., 5.])], weights), 0.)
        metrics.after('38', [False])
        self.assertEqual(metrics.metrics['38']['triggering_events'], 3)


class EvaluationTests(unittest.TestCase):
    def test_notebook_is_unexecuted_compiles_and_uses_both_xi_backends(self):
        path = ROOT/'Experiment 7/Model_free_heuristic.ipynb'
        notebook = json.loads(path.read_text(encoding='utf-8'))
        seen = set()
        for cell in notebook['cells']:
            self.assertNotIn(cell['id'], seen)
            seen.add(cell['id'])
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
        self.assertEqual(OPTIONS['training_backend'], 'xi')
        self.assertEqual(OPTIONS['evaluation']['backend'], 'xi')

    def test_end_to_end_synthetic_bandits_cache_and_common_evaluation(self):
        scenario, horizons, _, matrices = rap_inputs()
        options = deepcopy(OPTIONS)
        options['checkpoint_count'] = 2
        options['evaluation']['n_sequences'] = 2
        with tempfile.TemporaryDirectory() as tmp:
            prepared = {'parameters': deepcopy(PARAMS), 'options': options,
                'horizon_medians': horizons, 'training_horizons': dict(horizons),
                'bounds': dict.fromkeys(horizons, np.array([100000., 2.])),
                'directory': Path(tmp), 'parameters_path': Path(tmp)/'settings.json',
                'identity': {'fixture': 'small-fixed-schedule'},
                'scenarios': {'training': {42: scenario}, 'evaluation': {1042: deepcopy(scenario)}}}
            with patch.object(experiment, 'check_settings'), \
                 patch.object(diagnostic, 'simulate_single_mdp_class', side_effect=AssertionError('No training')):
                results = {name: experiment.train_bandits(prepared, name, matrices, progress=False)
                           for name in ('UCB', 'KG')}
                self.assertFalse(results['UCB']['cache_hit'])
                self.assertTrue(experiment.train_bandits(prepared, 'UCB', matrices, progress=False)['cache_hit'])
                def fake_optimizer(objective, horizons, **kwargs):
                    space = ThresholdSpace(horizons)
                    x = np.array([np.zeros(space.dimension), np.ones(space.dimension)])
                    y = np.array([objective(space.unflatten(vector)) for vector in x])
                    self.assertTrue(np.all(y[:, 0] >= 0))
                    self.assertTrue(np.all(y[:, 1] <= 0))
                    return {'X': x, 'Y': y, 'history': [
                        {'step': i, 'n_evaluations': i+1} for i in range(2)]}
                with patch('model_calibration.morbo_runner.run_morbo', side_effect=fake_optimizer), \
                     patch('model_calibration.qnparego_runner.run_qnparego', side_effect=fake_optimizer):
                    bo = {name: experiment.run_model_based(prepared, name, matrices, progress=False)
                          for name in ('MORBO', 'qNParEGO')}
                comparison = experiment.compare_rts(prepared, matrices, results, bo, progress=False)
                self.assertEqual(len(comparison['rows']), 10)
                self.assertTrue(all(np.isfinite(row['RTS_hypervolume']) for row in comparison['rows']))
                for checkpoints in comparison['evaluations'].values():
                    for point in checkpoints:
                        for record in point['records']:
                            self.assertEqual(record['streams'], [(1042, 2042), (1042, 2043)])
                self.assertTrue(list((Path(tmp)/'Results/Comparisons').glob('*.pkl')))
                oracle = XiOracle(prepared, matrices)
                vector = np.zeros(oracle.space.dimension)
                first = oracle.evaluate(vector)
                second = oracle.evaluate(vector)
                self.assertTrue(second['cache_hit'])
                np.testing.assert_array_equal(first['values'], second['values'])

    def test_numerical_failure_is_saved_without_resampling_or_false_hv(self):
        scenario, horizons, _, matrices = rap_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            prepared = {'parameters': PARAMS, 'options': OPTIONS, 'horizon_medians': horizons,
                'bounds': dict.fromkeys(horizons, np.array([100000., 2.])), 'directory': Path(tmp),
                'identity': {'fixture': 'numerical-failure'},
                'scenarios': {'evaluation': {1042: scenario}}}
            oracle = XiOracle(prepared, matrices)
            with patch.object(XiEnvironment, 'objective', side_effect=FloatingPointError('test overflow')) as predict:
                result = oracle.evaluate_set(np.zeros((1, oracle.space.dimension)), progress=False)
                self.assertEqual(predict.call_count, 2)
            self.assertEqual(result['excluded_candidates'], 1)
            self.assertTrue(np.isnan(result['hypervolume']))
            self.assertEqual(len(result['records'][0]['failures']), 2)
            self.assertTrue(oracle.evaluate(np.zeros(oracle.space.dimension))['cache_hit'])

    def test_recommended_sequences_use_only_current_arms_and_explicit_fallback(self):
        space = ThresholdSpace({(5, 3): 3, '38': 2, '46': 0})
        vectors, unseen = recommended_sequences(space, {(5, 3): [0, 2], '38': [], '46': []},
            SETTINGS['arms'], count=8, seed=10)
        self.assertEqual(unseen, ['38'])
        for vector in vectors:
            seq = space.unflatten(vector)
            self.assertTrue(set(seq[(5, 3)]).issubset({0., .5}))
            np.testing.assert_array_equal(seq['38'], [1., 1.])
        again, _ = recommended_sequences(space, {(5, 3): [0, 2], '38': [], '46': []},
            SETTINGS['arms'], count=8, seed=10)
        np.testing.assert_array_equal(vectors, again)

    def test_rts_averages_before_clipping_and_excludes_incomplete_sequences(self):
        # Mean cost=(1,0), exactly the reference: RTS HV=0. Clipping each
        # realization first would wrongly make a positive utility vector.
        result = rts_hypervolume(np.array([[[2., -2.], [0., 2.]]]), [1., 1.], [1., 0.])
        self.assertEqual(result['hypervolume'], 0.)
        data = np.array([[[0., -1.], [0., -1.]], [[np.nan, np.nan], [0., -3.]]])
        result = rts_hypervolume(data, [1., 1.], [1., 0.], directions=4096)
        self.assertAlmostEqual(result['hypervolume'], 1., places=5)
        self.assertEqual(result['excluded_candidates'], 1)
        self.assertTrue(np.isnan(result['mean_objectives'][1]).all())

    def test_cache_identity_changes_with_xi_and_results_reuse(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            fn = lambda: calls.append(1) or {'pair': [5., -2.]}
            self.assertFalse(cached_call(tmp, {'Xi': np.eye(4)}, fn)[1])
            self.assertTrue(cached_call(tmp, {'Xi': np.eye(4)}, fn)[1])
            self.assertFalse(cached_call(tmp, {'Xi': 2*np.eye(4)}, fn)[1])
        self.assertEqual(len(calls), 2)

    def test_bo_checkpoint_excludes_invalid_penalties_and_future_candidates(self):
        result = {'X': np.array([[0.], [.3], [.5], [1.]]),
                  'Y': np.array([[1., -1.], [3., 3.], [2., -2.], [0., -4.]]),
                  'valid': np.array([True, False, True, True])}
        np.testing.assert_array_equal(bo_candidates(result, {'n_evaluations': 3}), [[0.], [.5]])


if __name__ == '__main__':
    unittest.main()
