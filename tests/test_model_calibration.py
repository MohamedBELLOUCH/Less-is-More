"""Calibration geometry/statistics and mocked orchestration; no WLAN experiment."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from shapely.geometry import box
from shapely import wkb
from shapely.ops import unary_union

from model_calibration import geometry, fitting, rapsova
from architectures import architecture_classes, make_q_network
from experiment_analysis.transfer_learning import _seeded
from mobility import HoldingTimeField

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ROOT / 'Model calibration/simulation_parameters.json'


class CalibrationGeometryTests(unittest.TestCase):
    def test_voronoi_covers_window_with_collinear_sites_and_leftover(self):
        sites = np.array([[1., 5.], [5., 5.], [9., 5.]])
        cells = geometry.bounded_voronoi_cells(sites, (0, 10, 0, 10))
        np.testing.assert_allclose([p.area for p in cells], [30., 40., 30.])
        self.assertAlmostEqual(unary_union(cells).area, 100.)
        # AP 1 is an unsampled leftover; selected APs 0 and 2 must not own its cell.
        allowed = unary_union([cells[0], cells[2]])
        self.assertFalse(allowed.covers(box(4, 4, 6, 6)))

    def test_whole_rectangle_coverage_rejects_a_hole(self):
        params = rapsova.load_parameters(PARAMETERS)
        allowed = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
        bad, good = (1., 9., 1., 9.), (0., 3., 0., 3.)
        with patch.object(geometry, '_region_proposals', return_value=np.array([bad, good])):
            regions = geometry.sample_regions(allowed, 1, params, np.random.default_rng(1), 2)
        self.assertEqual(regions, [good])
        with patch.object(geometry, '_region_proposals', return_value=np.array([bad])):
            with self.assertRaisesRegex(ValueError, 'exhausted 2 local proposals'):
                geometry.sample_regions(allowed, 1, params, np.random.default_rng(1), 2)

    def test_bounding_box_proposals_preserve_original_conditional_side_law(self):
        from scipy.integrate import quad
        from scipy.stats import norm

        sampler = geometry.STARegionSampler((0, 10, 0, 12), 3., 1., 1e-6)
        proposals = geometry._region_proposals(
            sampler, (2., 3., 6., 8.), np.random.default_rng(981), 100000)
        self.assertGreater(len(proposals), 10000)
        sides = proposals[:, [1, 3]] - proposals[:, [0, 2]]
        for axis, (local, window) in enumerate(((4., 10.), (5., 12.))):
            # The old sampler's conditional density is proportional to
            # Normal(s; 3, 1) * (local - s)/(window - s), not just Normal(s).
            def density(s):
                return norm.pdf(s, 3., 1.) * (local - s)/(window - s)
            mass = quad(density, 0, local)[0]
            expected = quad(lambda s: s*density(s), 0, local)[0] / mass
            self.assertAlmostEqual(sides[:, axis].mean(), expected, delta=.025)
        self.assertTrue((proposals[:, [0, 2]] >= [2., 3.]).all())
        self.assertTrue((proposals[:, [1, 3]] <= [6., 8.]).all())

    def test_constant_sides_and_infeasible_geometry(self):
        params = rapsova.load_parameters(PARAMETERS)
        params.update(area_sides=(10, 12), sta_region_side_mean=5., sta_region_side_variance=0.)
        allowed = box(0, 0, 10, 12)
        regions = geometry.sample_regions(allowed, 3, params, np.random.default_rng(12))
        sides = np.asarray(regions)[:, [1, 3]] - np.asarray(regions)[:, [0, 2]]
        np.testing.assert_allclose(sides, 5.)
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            geometry.sample_regions(box(0, 0, 4, 4), 1, params, np.random.default_rng(12))

    def test_union_removes_roundoff_seams_without_filling_real_gaps(self):
        params = rapsova.load_parameters(PARAMETERS)
        sites = np.array([[5., 5.], [15., 5.]])
        for gap, connects in ((1e-14, True), (1e-4, False)):
            cells = [box(0, 0, 10 - gap, 10), box(10 + gap, 0, 20, 10)]
            with patch.object(geometry, 'neyman_scott_AP_placement', return_value=sites), \
                    patch.object(geometry, 'bounded_voronoi_cells', return_value=cells):
                result = geometry.generate_cluster_pairs(params, 2, 2, 30., rng=np.random.default_rng(9))
            allowed = wkb.loads(result['pairs'][0]['allowed_region_wkb'])
            self.assertEqual(allowed.covers(box(8, 2, 12, 7)), connects)

    def test_geometry_for_all_thirteen_breadth_seeds_without_training(self):
        params = rapsova.load_parameters(PARAMETERS)
        params['seed'] = 42
        for breadth in range(13):
            rng = np.random.default_rng(rapsova._seed(params, (5, 3), breadth, 0, 0))
            rng.integers(1)  # Same draw for the single configured alpha pair.
            result = geometry.generate_cluster_pairs(params, 5, 3, 30., rng=rng)
            for pair in result['pairs']:
                self.assertEqual(len(pair['sta_regions']), 5)
                allowed = wkb.loads(pair['allowed_region_wkb'])
                for xmin, xmax, ymin, ymax in pair['sta_regions']:
                    self.assertTrue(allowed.covers(box(xmin, ymin, xmax, ymax)))
                    sizes = (np.floor(np.array([xmax, ymax]) / params['alpha_6'])
                             - np.ceil(np.array([xmin, ymin]) / params['alpha_6']) + 1)
                    self.assertTrue((sizes >= 1).all() and np.prod(sizes) >= 2)
            if breadth == 7:
                replay_rng = np.random.default_rng(rapsova._seed(params, (5, 3), breadth, 0, 0))
                replay_rng.integers(1)
                replay = geometry.generate_cluster_pairs(params, 5, 3, 30., rng=replay_rng)
                self.assertEqual(result['pairs'][0]['sta_regions'], replay['pairs'][0]['sta_regions'])

    def test_exact_partition_and_full_deployment_cells(self):
        params = rapsova.load_parameters(PARAMETERS)
        # Fixed geometry avoids launching the user's scenario generator.
        sites = np.array([[5., 5.], [15., 5.], [5., 15.], [35., 35.],
                          [45., 35.], [35., 45.], [25., 25.]])
        with patch.object(geometry, 'neyman_scott_AP_placement', side_effect=[sites[:1], sites]):
            result = geometry.generate_cluster_pairs(params, 2, 3, 30., rng=np.random.default_rng(9))
        self.assertEqual(result['placement_attempts'], 2)
        self.assertEqual(len(result['pairs']), 2)
        self.assertEqual(len(set(result['selected_ap_indices'])), 6)
        cells = geometry.bounded_voronoi_cells(sites, result['window'])
        for pair in result['pairs']:
            self.assertEqual(pair['ap_positions'].shape, (3, 2))
            self.assertEqual(len(pair['sta_regions']), 2)
            allowed = wkb.loads(pair['allowed_region_wkb'])
            self.assertLess(allowed.symmetric_difference(unary_union([cells[i] for i in pair['ap_indices']])).area, 1e-8)
            for xmin, xmax, ymin, ymax in pair['sta_regions']:
                self.assertTrue(allowed.covers(box(xmin, ymin, xmax, ymax)))


class CalibrationStatisticsTests(unittest.TestCase):
    def test_fixed_pair_preserves_predictions_with_three_identifiable_columns(self):
        rng = np.random.default_rng(71)
        history = rng.uniform(1, 10, (30, 2))
        x = np.column_stack([history, np.full((30, 2), [5., 5.])])
        design = np.column_stack([history, np.ones(30)])
        y = design @ rng.normal(size=(3, 4)) + rng.normal(0, .1, (30, 4))
        result = fitting.regress_calibration(x, y)
        expected = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        np.testing.assert_allclose(x @ result['Xi'], expected, atol=1e-12)
        np.testing.assert_allclose(result['Xi'][2], result['Xi'][3])
        residual = y - expected
        np.testing.assert_allclose(result['Sigma'], residual.T @ residual / 27)
        self.assertEqual(result['Xi'].shape, (4, 4))
        self.assertEqual(result['diagnostics']['rank'], 3)
        self.assertEqual(result['diagnostics']['fixed_parameter_pair'], [5., 5.])
        params = rapsova.load_parameters(PARAMETERS)
        params['calibration']['parameter_pairs'] = [[5., 5.]]
        rapsova.validate_parameters(params)
        x[:, 1] = x[:, 0]
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            fitting.regress_calibration(x, y)

    def test_exact_ou_fit_recovers_synthetic_parameters_in_original_units(self):
        rng = np.random.default_rng(321)
        kappa, mu, sigma = .35, 1000., 80.
        a = np.exp(-kappa)
        std = sigma * np.sqrt((1 - a*a) / (2*kappa))
        r = np.empty(5000)
        r[0] = 500.
        for i in range(1, len(r)):
            r[i] = mu + (r[i-1] - mu)*a + rng.normal(0, std)
        fitted = fitting.fit_ou(r)
        np.testing.assert_allclose(fitted['parameters'], [kappa, mu, sigma], rtol=.1)
        np.testing.assert_allclose(np.exp(fitted['log_parameters']), fitted['parameters'])
        self.assertFalse(any(fitted['at_positive_floor']))
        with self.assertRaisesRegex(ValueError, 'Constant'):
            fitting.fit_ou(np.ones(20))

    def test_regression_has_no_intercept_and_correct_covariance(self):
        rng = np.random.default_rng(20)
        x = rng.uniform(1, 3, (100, 4)) * [1000, 500, 30, 10]
        true_xi = rng.normal(size=(4, 4))
        y = x @ true_xi + rng.normal(size=(100, 4)) + 12
        result = fitting.regress_calibration(x, y)
        expected = np.linalg.lstsq(x, y, rcond=None)[0]
        np.testing.assert_allclose(result['Xi'], expected, rtol=1e-10)
        residual = y - x @ expected
        np.testing.assert_allclose(result['Sigma'], residual.T @ residual / 96)
        self.assertTrue(np.all(np.linalg.eigvalsh(result['Sigma']) >= -1e-10))
        x[:, 3] = 2*x[:, 2]
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            fitting.regress_calibration(x, y)


class CalibrationOrchestrationTests(unittest.TestCase):
    def test_visit_uses_shared_physics_and_exact_response_clock(self):
        params = rapsova.load_parameters(PARAMETERS)
        params['calibration'].update(beta_3=4, beta_4=4, episode_length=13)
        field = HoldingTimeField([[10., 10.], [30., 30.]], [.3, .8], 10.)
        cluster = {'ap_positions': np.array([[10., 10.], [30., 30.]]),
                   'sta_regions': [(8., 12., 8., 12.), (28., 32., 28., 32.)]}
        with _seeded(7):
            env, times = rapsova.make_cluster(params, (2, 2), cluster, field, 4)
            initial = make_q_network(2, 2, 'DQN').get_parameters()
        np.testing.assert_allclose(np.diff(times), .01 + 2**2/4000)
        self.assertEqual(len(times), 53)
        self.assertEqual(env.beta, params['beta'])
        self.assertEqual(env.reward_mode, params['reward_mode'])
        for sta, region in zip(env.stas, cluster['sta_regions']):
            for t in (0., times[-1]):
                x, y = sta.get_position(t)
                self.assertTrue(sta.is_active(t))
                self.assertTrue(region[0] <= x <= region[1] and region[2] <= y <= region[3])
        branch = {'field': field, 'geometry': {'pairs': [cluster]}}
        original = deepcopy(initial)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            visit = rapsova._train_visit(params, (2, 2), branch, 0, 0, initial, .5, 'DQN', False)
        finally:
            torch.set_num_threads(previous_threads)
        self.assertEqual(visit['episodes'], 4)
        self.assertEqual(len(visit['episode_rewards']), 4)
        self.assertTrue(np.isfinite(visit['episode_rewards']).all())
        self.assertAlmostEqual(visit['final_epsilon'], .5*.999**3)
        for key, tensor in initial.items():
            torch.testing.assert_close(tensor, original[key])
            torch.testing.assert_close(visit['initial_parameters'][key], original[key])

    def test_history_order_weight_epsilon_transfer_reset_and_resume(self):
        params = rapsova.load_parameters(PARAMETERS)
        params['calibration'].update(beta_1=3, beta_2=3)
        transfers = []

        def branch(config, pair, p, architecture):
            return {'alpha_1': [5, 15, 30][p], 'alpha_7': [10, 5, 20][p],
                    'initial_parameters': {'critic': torch.tensor([float(p)]),
                                           'proposal': torch.tensor([float(p+10)])}, 'visits': []}

        def train(config, pair, b, p, q, theta, epsilon, architecture, progress):
            transfers.append((p, q, deepcopy(theta), epsilon))
            rewards = np.array([1., 5., 3., 2.]) + p*20 + q*3
            return {'episode_rewards': rewards, 'initial_parameters': deepcopy(theta),
                    'final_parameters': {k: value+1 for k, value in theta.items()},
                    'initial_epsilon': epsilon, 'final_epsilon': epsilon*.8}

        def fit(rewards, options):
            return {'log_parameters': np.log([.2, rewards.mean(), 1.]), 'at_positive_floor': [False]*3}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'parameters.json'
            path.write_text(json.dumps(params))
            with patch.object(rapsova, '_make_branch', side_effect=branch), \
                 patch.object(rapsova, '_train_visit', side_effect=train) as training, \
                 patch.object(rapsova, 'fit_ou', side_effect=fit) as fits:
                results = rapsova.run_calibration(path, progress=False)
                self.assertEqual(training.call_count, 9)
                result = results[5, 3]
                for i, (p, q, theta, epsilon) in enumerate(transfers):
                    self.assertEqual(theta['critic'].item(), p+q)
                    self.assertEqual(theta['proposal'].item(), p+q+10)
                    self.assertAlmostEqual(epsilon, .8**q)
                    if q == 0:
                        np.testing.assert_array_equal(result['X'][i, :2], [0, 0])
                    else:
                        np.testing.assert_allclose(result['X'][i, :2],
                                                   [5+p*20+(q-1)*3, 2.75+p*20+(q-1)*3])
                    self.assertEqual(result['Y'][i, 3], 1+p*20+q*3)
                second = rapsova.run_calibration(path, progress=False)[5, 3]
                self.assertEqual(training.call_count, 9)
                self.assertEqual(fits.call_count, 9)
                np.testing.assert_array_equal(second['Xi'], result['Xi'])
                self.assertTrue((Path(result['output_directory']) / 'Xi.csv').is_file())
                with Path(result['checkpoint_path']).open('rb') as handle:
                    saved = pickle.load(handle)
                self.assertEqual(len(saved['branches']), 3)
                # The JSON is reread: a reward-parameter change selects new work.
                params['beta'] = params['beta'] + 1
                path.write_text(json.dumps(params))
                third = rapsova.run_calibration(path, progress=False)[5, 3]
                self.assertNotEqual(third['signature'], result['signature'])
                self.assertEqual(training.call_count, 18)

    def test_failed_fit_preserves_training_and_retry_reuses_it(self):
        params = rapsova.load_parameters(PARAMETERS)
        params['calibration'].update(beta_1=3, beta_2=2)
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(rapsova, '_make_branch', return_value={
                 'initial_parameters': {}, 'visits': [], 'alpha_1': 5, 'alpha_7': 10}), \
             patch.object(rapsova, '_train_visit', return_value={'episode_rewards': np.arange(4.)}) as trainer, \
             patch.object(rapsova, 'fit_ou', side_effect=RuntimeError('synthetic failure')):
            path = Path(temp)/'params.json'
            path.write_text(json.dumps(params))
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, 'Training is saved'):
                    rapsova.run_calibration(path, progress=False)
            self.assertEqual(trainer.call_count, 1)

    def test_agent_epsilon_uses_existing_update_schedule_and_aql_copies_both_models(self):
        class TinyEnv:
            num_stas, num_aps = 2, 2
            def reset(self, t):
                return self._get_state(t)
            def _get_state(self, t):
                return np.ones(8, dtype=np.float32)
            def step(self, action, t):
                return 1.
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            for architecture in ('DQN', 'DQA', 'AQL'):
                with self.subTest(architecture=architecture), _seeded(11):
                    _, agent_class, _ = architecture_classes(architecture)
                    initial = make_q_network(2, 2, architecture).get_parameters()
                    first = agent_class(TinyEnv(), initial, epsilon_start=1., device='cpu')
                    first.train(4, max_steps=13, decision_times=np.arange(53.)*.01, verbose=False)
                    self.assertEqual(first.step_count, 3)  # 52 transitions, warmup batch 50.
                    self.assertAlmostEqual(first.epsilon, .999**3)
                    outgoing = first.get_parameters()
                    second = agent_class(TinyEnv(), outgoing, epsilon_start=first.epsilon, device='cpu')
                    self.assertEqual(len(second.replay_buffer), 0)
                    self.assertEqual(second.step_count, 0)
                    self.assertEqual(second.epsilon, first.epsilon)
                    for key, tensor in second.get_parameters().items():
                        torch.testing.assert_close(tensor, outgoing[key])
                    if architecture == 'AQL':
                        self.assertTrue(any('proposal' in key for key in outgoing))
        finally:
            torch.set_num_threads(previous_threads)

    def test_notebook_compiles_and_uses_live_json(self):
        notebook = json.loads((PARAMETERS.parent/'RAPSOVA.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook>', 'exec')
        params = rapsova.load_parameters(PARAMETERS)
        self.assertEqual(params['training_device'], 'cpu')
        self.assertEqual(rapsova.validate_parameters(params), [(5, 3)])
        params['calibration']['beta_3'] = 1
        with self.assertRaisesRegex(ValueError, 'beta_3'):
            rapsova.validate_parameters(params)


if __name__ == '__main__':
    unittest.main()
