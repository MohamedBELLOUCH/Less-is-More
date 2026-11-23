"""Stage contracts: real scheduling/gates, class scaling, and safe integration."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiment_pipeline import Generate, Simulate, Evaluate, Predict
from experiment_analysis import single_class
from model_calibration import diagnostic
from project_paths import PROJECT_ROOT, source_files, source_name
from test_calibration_diagnostics_functions import scripted_fixture, REWARDS
from test_rapsova_calibration_diagnostic import fixture
from wlan_parameters import default_simulation_params


class PipelineTests(unittest.TestCase):
    def test_public_import_is_independent_of_optional_engines_and_backend_runtime(self):
        code = (
            'import sys; sys.path.insert(0, sys.argv[1]); '
            'from experiment_pipeline import Generate, Simulate, Evaluate, Predict; '
            "assert not {'torch', 'numpy', 'ns3_backend.client', 'model_calibration'} & set(sys.modules)"
        )
        result = subprocess.run([sys.executable, '-S', '-c', code, str(PROJECT_ROOT/'src')],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_protocol_fails_before_any_engine_is_imported(self):
        with patch('experiment_pipeline._dispatch.import_module') as load:
            for stage in (Generate, Simulate, Evaluate, Predict):
                with self.subTest(stage=stage.__name__), self.assertRaisesRegex(ValueError, 'protocol'):
                    stage({}, protocol='misspelled')
            load.assert_not_called()

    def test_real_and_predicted_stages_share_upload_gate_batches_and_metrics(self):
        calibration, scenario = scripted_fixture()
        unchanged = pickle.dumps(scenario)
        sequence = [20., 0., 100., 0., 0.]
        with patch.object(single_class, 'NetworkSREnvironment') as radio:
            radio.return_value.dt = .01
            actual = Simulate(scenario, calibration, protocol='rapsova_diagnostic',
                              threshold_sequence=sequence, progress=False, return_details=True)
        with patch.object(diagnostic, 'simulate_rewards_from_xi',
                          side_effect=[{'paths': np.array([r])} for r in REWARDS]), \
             patch.object(diagnostic, 'simulate_single_mdp_class',
                          side_effect=AssertionError('Prediction must not train')):
            predicted = Predict(scenario, (5, 3), calibration['Xi'], sequence,
                                progress=False, return_details=True)
        self.assertEqual(actual['metrics'], predicted['metrics'])
        self.assertEqual(actual['uploads'], 2)
        self.assertGreater(actual['metrics'][0], 0)
        self.assertGreater(actual['metrics'][1], 0)
        self.assertEqual(actual['qdb_quality_history'], predicted['qdb_quality_history'])
        self.assertEqual(pickle.dumps(scenario), unchanged)

    def test_normalized_prediction_scales_exactly_once_and_does_not_change_inputs(self):
        calibration, scenario = fixture()
        xi, normalized = calibration['Xi'].copy(), np.linspace(0., 1., 5)
        original = pickle.dumps((scenario, xi, normalized))
        scaled = 60 * 5 * 3 * normalized
        direct = diagnostic.run_xi_prediction(
            scenario, calibration, threshold_sequence=scaled, seed=12, progress=False)
        predicted = Predict(scenario, (5, 3), xi, normalized,
                            normalized=True, seed=12, progress=False)
        literal = Predict(scenario, (5, 3), xi, scaled, seed=12, progress=False)
        self.assertEqual(direct, predicted)
        self.assertEqual(predicted, literal)
        self.assertEqual(pickle.dumps((scenario, xi, normalized)), original)
        with self.assertRaisesRegex(ValueError, 'normalized=True'):
            Predict(scenario, (5, 3), xi, normalized, threshold_scaling={})

    def test_generate_and_evaluate_preserve_seeded_physical_layout_and_source(self):
        params = default_simulation_params()
        params['beta'] = .07
        original = deepcopy(params)
        before = pickle.dumps((random.getstate(), np.random.get_state()))
        env = Generate(params, (2, 2), protocol='evaluation_cluster', duration=.05, seed=19)
        again = Generate(params, (2, 2), protocol='evaluation_cluster', duration=.05, seed=19)
        np.testing.assert_array_equal([a.position for a in env.aps], [a.position for a in again.aps])
        self.assertEqual(params, original)
        self.assertEqual(before, pickle.dumps((random.getstate(), np.random.get_state())))
        saved = pickle.dumps(env)
        measured = Evaluate(env, [0., .01, .02, .03, .04], protocol='max_rssi',
                            seed=20, end_time=.05, progress=False)
        self.assertTrue(np.isfinite(measured['window_mean_throughput_mbps']))
        self.assertTrue(0 < measured['mean_jain_index'] <= 1.)
        self.assertEqual(pickle.dumps(env), saved)

    def test_all_notebooks_use_stages_and_keep_engines_out_of_execution_cells(self):
        forbidden = {
            'generate_and_save_scenario', 'load_or_generate_experiment_scenario',
            'simulate_single_mdp_class', 'evaluate_threshold_experiment', 'evaluate_arm',
            'evaluate_network', 'diagnostic.run_real_training', 'diagnostic.run_xi_prediction',
            'sr_diagnostic.run_real', 'sr_diagnostic.run_prediction', 'simulate_rewards_from_xi',
        }
        for path in sorted(PROJECT_ROOT.glob('Experiment */*.ipynb')):
            notebook = json.loads(path.read_text(encoding='utf-8'))
            code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
            tree = ast.parse(code)
            calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
            with self.subTest(notebook=path.name):
                self.assertTrue(calls & {'Generate', 'Simulate', 'Evaluate', 'Predict'})
                self.assertFalse(calls & forbidden)
                self.assertFalse({'make_target_evaluation_network', 'evaluate_threshold_experiment'} &
                                 {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})

    def test_package_is_installed_and_included_in_every_source_fingerprint(self):
        import tomllib
        config = tomllib.loads((PROJECT_ROOT/'pyproject.toml').read_text(encoding='utf-8'))
        self.assertIn('experiment_pipeline', config['tool']['setuptools']['packages'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root/'src/experiment_pipeline'
            package.mkdir(parents=True)
            (package/'simulate.py').write_text('VERSION = 1\n')
            files = source_files(root)
            self.assertIn('experiment_pipeline/simulate.py', {source_name(p, root) for p in files})


if __name__ == '__main__':
    unittest.main()
