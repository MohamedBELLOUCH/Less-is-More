"""Paired metric replay contracts without generating a scenario or training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model_calibration import diagnostic as d
from experiment_analysis.paper_metrics import class_paper_metrics

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    params = d.load_parameters(ROOT / 'Model calibration/simulation_parameters.json')
    params['calibration']['episode_length'] = 2
    xi = np.zeros((4, 4))
    xi[2] = np.r_[np.log([.4, 100., 2.]), 60.] / params["calibration"]["parameter_pairs"][0][0]
    calibration = {'parameters': params, 'target_class': (5, 3), 'Xi': xi,
                   'result_directory': 'synthetic', 'matrix_sha256': 'synthetic'}
    # Starts at 2 happen before uploads at 2. Visit c overlaps a/b and must
    # retain its time-1 download. Visit e starts before c's time-3 upload.
    schedules = [[0., .5, 1., 2.], [0., .5, 1., 2.],
                 [1., 1.5, 2.5, 3.], [2., 2.5, 3., 4.],
                 [3., 3.5, 4.5, 5.], [5., 5.25, 5.5, 6.]]
    agents, times = {}, {}
    for i, ts in enumerate(schedules):
        key = (0, i, 0)
        agents[key] = SimpleNamespace(MDP_class=(5, 3), first_decision_time=ts[0],
                    upload_instant=ts[-1], n_interactions=len(ts), episode_length=2,
                    controlled_stas=list(range(5)), controlled_aps=list(range(3)))
        for t in ts:
            times.setdefault(t, []).append(key)
    # An unrelated controller is present but may never learn or affect metrics.
    agents[(9, 9, 9)] = SimpleNamespace(MDP_class=(2, 2))
    times[0.].append((9, 9, 9))
    scenario = {'simulation_params': d.diagnostic_parameters(calibration),
                'subcontrollers_agents': agents, 'decision_times_dict': dict(sorted(times.items())),
                'Free_STAs': {}, 'STAs': [], 'APs': []}
    return calibration, scenario


class RAPSOVADiagnosticTests(unittest.TestCase):
    def test_prediction_strict_gate_batching_lineage_and_no_training(self):
        calibration, scenario = fixture()
        sampled = [[10., 20.], [15., 25.], [40., 60.], [10., 20.], [60., 80.], [70., 70.]]
        features = []
        def simulate(xi, x, count, **kwargs):
            features.append(x.copy())
            self.assertEqual(count, 2)
            return {'paths': np.array([sampled[len(features)-1]])}
        with patch.object(d, 'simulate_rewards_from_xi', side_effect=simulate), \
             patch.object(d, 'simulate_single_mdp_class', side_effect=AssertionError('Must not train')):
            result = d.run_xi_prediction(scenario, calibration, progress=False, return_details=True)
        np.testing.assert_array_equal(np.asarray(features)[:4, :2], np.zeros((4, 2)))
        np.testing.assert_array_equal(features[4][:2], [25., 20.])
        np.testing.assert_array_equal(features[5][:2], [60., 50.])
        rows = result['history']
        self.assertEqual([r['upload_gate_passed'] for r in rows], [True, True, True, False, True, False])
        self.assertEqual(result['uploads'], 4)  # Both simultaneous uploads count.
        self.assertEqual(rows[0]['Q_QDB_before_upload'], 0.)
        self.assertEqual(rows[1]['Q_QDB_before_upload'], 0.)
        self.assertEqual(rows[-1]['Q_QDB_before_upload'], 70.)  # Strict >, equality rejects.
        self.assertEqual(result['qdb_quality_history'][-1]['Q_QDB'], 70.)
        paper = class_paper_metrics(result)
        self.assertEqual(result['metrics'], (4*paper['local_update_bytes'], paper['learning_performance']))
        self.assertEqual(len(rows), 6)
        self.assertEqual(scenario['subcontrollers_agents'][0, 0, 0].episode_length, 2)

    def test_empty_and_truncated_visits_cannot_add_uploads(self):
        calibration, scenario = fixture()
        end_index = sorted(scenario['decision_times_dict']).index(1.) + 1
        with patch.object(d, 'simulate_rewards_from_xi', return_value={'paths': np.array([[25.]])}):
            result = d.run_xi_prediction(scenario, calibration, max_steps=end_index,
                                         progress=False, return_details=True)
        self.assertEqual(result['metrics'], (0, 0))
        self.assertEqual(len(result['history']), 3)
        self.assertEqual(len(result['history'][-1]['cumulative_rewards']), 0)
        self.assertTrue(all(r['upload_gate_passed'] is None for r in result['history']))
        self.assertEqual(result['paper_metrics']['truncated_visits_excluded'], 3)

    def test_real_delegates_to_experiment1_without_overriding_settings(self):
        calibration, scenario = fixture()
        def engine(actual, target, **kwargs):
            self.assertIs(actual, scenario)
            self.assertEqual(target, (5, 3))
            self.assertEqual(kwargs['threshold'], 200.)
            self.assertEqual(kwargs['fixed_cca_dbm'], -82.)
            self.assertEqual(kwargs['omega'], 0.)
            self.assertTrue(callable(kwargs['progress']))
            rows = [{'identifier': (0, i, 0), 'MDP_class': target,
                     'scheduled_upload_time': float(i+1), 'scheduled_upload_reached': True,
                     'upload_gate_passed': False, 'cumulative_rewards': [10., 20.]}
                    for i in range(3)]
            return {'target_class': target, 'threshold': kwargs['threshold'],
                    'training_steps': len(actual['decision_times_dict']), 'training_end_time': 6.,
                    'history': rows, 'qdb_quality_history': [],
                    'qdb': SimpleNamespace(QDB={target: [({'weight': torch.zeros(2)}, 1.), 0, 0., []]})}
        with patch.object(d, 'simulate_single_mdp_class', side_effect=engine) as run:
            values = d.run_real_training(scenario, calibration, 200., progress=False)
        run.assert_called_once()
        self.assertEqual(values[0], 0)
        self.assertGreater(values[1], 0)
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(d, 'simulate_single_mdp_class', side_effect=engine) as run:
            first = d.run_real_training(scenario, calibration, 200., progress=False, cache_directory=cache)
            second = d.run_real_training(scenario, calibration, 200., progress=False, cache_directory=cache)
            self.assertEqual(first, second)
            run.assert_called_once()

    def test_saved_matrix_matching_and_live_json(self):
        calibration, _ = fixture()
        params = calibration['parameters']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/'simulation_parameters.json'
            path.write_text(json.dumps(params))
            folder = root/'Results/n5_m3/synthetic'
            folder.mkdir(parents=True)
            np.savez(folder/'calibration.npz', Xi=calibration['Xi'])
            meta = {'schema':d.SCHEMA, 'target_class':[5,3], 'architecture':'DQA', 'parameters':params}
            (folder/'metadata.json').write_text(json.dumps(meta))
            # A more recently saved varying-pair fit is incompatible, not a
            # reason to reject the fixed-pair fit already present.
            old = root/'Results/n5_m3/varying-pairs'
            old.mkdir()
            old_meta = deepcopy(meta)
            old_meta['parameters']['calibration']['parameter_pairs'] = [[5.,5.],[5.,10.]]
            (old/'metadata.json').write_text(json.dumps(old_meta))
            np.savez(old/'calibration.npz', Xi=calibration['Xi'])
            loaded = d.load_calibrated_xi(path)
            self.assertEqual(Path(loaded['result_directory']), folder)
            np.testing.assert_array_equal(loaded['Xi'], calibration['Xi'])
            changed = deepcopy(params)
            changed['beta'] += 1
            path.write_text(json.dumps(changed))
            with self.assertRaises(FileNotFoundError):
                d.load_calibrated_xi(path)
        _, scenario = fixture()
        scenario['simulation_params']['alpha_7'] += 1.
        with self.assertRaisesRegex(ValueError, 'alpha values'):
            d.run_xi_prediction(scenario, calibration, progress=False)

    def test_percentage_error_and_repeatability(self):
        e = d.rmspe([100., 200., 0.], [110., 160., 7.])
        self.assertAlmostEqual(e['rmspe_percent'], 100*np.sqrt((.1**2+.2**2)/2))
        self.assertEqual(e['valid_pairs'], 2)
        self.assertEqual(e['zero_reference_pairs'], 1)
        self.assertTrue(np.isnan(d.rmspe([0.], [0.])['rmspe_percent']))
        calibration, scenario = fixture()
        a = d.run_xi_prediction(scenario, calibration, seed=11, progress=False, return_details=True)
        b = d.run_xi_prediction(scenario, calibration, seed=11, progress=False, return_details=True)
        self.assertEqual(a['metrics'], b['metrics'])
        for x,y in zip(a['history'], b['history']):
            np.testing.assert_array_equal(x['cumulative_rewards'],y['cumulative_rewards'])

    def test_notebook_compiles_and_prediction_does_not_read_real_results(self):
        n = json.loads((ROOT/'Model calibration/RAPSOVA_calibration_diagnostic.ipynb').read_text(encoding='utf-8'))
        for c in n['cells']:
            if c['cell_type']=='code':
                compile(''.join(c['source']), c['id'], 'exec')
        cell = next(c for c in n['cells'] if c['id']=='diagnostic-predicted')
        source = '\n'.join(s for s in cell['source'] if not s.startswith('#'))
        self.assertNotIn('real_results',source)


if __name__ == '__main__':
    unittest.main()
