"""Saved Experiment 1 settings and exact code parity; no experiment execution."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from experiment_analysis import single_class
from experiment_pipeline import Generate, Simulate
from experiment_analysis.experiment1_settings import load_experiment1_settings
from model_calibration import diagnostic

ROOT = Path(__file__).resolve().parents[1]


class Experiment1DiagnosticParityTests(unittest.TestCase):
    def test_simulator_and_cache_definitions_equal_experiment1(self):
        nb = json.loads((ROOT/'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        scope = {}
        for cell in nb['cells']:
            if cell.get('id') in ('exp1-training-implementation', 'exp1-scenario-cache'):
                exec(''.join(cell['source']), scope)
        for name in ('generation_signature', 'scenario_duration_complete',
                     'single_class_fallback'):
            self.assertIs(scope[name], getattr(single_class, name))
        self.assertIs(scope['Generate'], Generate)
        self.assertIs(scope['Simulate'], Simulate)

    def test_settings_read_current_json_and_saved_notebook_controls(self):
        params, options = load_experiment1_settings(ROOT)
        original = json.loads((ROOT/'Experiment 1/simulation_parameters.json').read_text())
        for key in ('N_APs', 'alpha_1', 'alpha_4', 'alpha_7', 'beta', 'simulation_time_horizon'):
            self.assertEqual(params[key], original[key])
        self.assertEqual(tuple(original['controller_capacity']), params['controller_capacity'])
        self.assertEqual(options['scenario_seed'], original['seed'])
        self.assertEqual(options['target_class'], original['target_mdp_class'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'Experiment 1').mkdir()
            path = root/'Experiment 1/simulation_parameters.json'
            path.write_text(json.dumps(original))
            nb = json.loads((ROOT/'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
            for c in nb['cells']:
                if c.get('id') == 'exp1-training-controls':
                    c['source'] = ['THRESHOLD_1 = 4.0\nTHRESHOLD_2 = 99.0\nOMEGA = 0.0\nMAX_STEPS = 150\nFIXED_CCA_DBM = -82.0\nTRAINING_SEED = 77\n']
            (root/'Experiment 1/Experiment_1.ipynb').write_text(json.dumps(nb))
            original.update(N_APs=42, seed=123, alpha_4=33., simulation_time_horizon=2500.)
            path.write_text(json.dumps(original))
            newer, controls = load_experiment1_settings(root)
            self.assertEqual(newer['N_APs'], 42)
            self.assertEqual(newer['alpha_4'], 33.)
            self.assertEqual(controls['scenario_seed'], 123)
            self.assertEqual(controls['training_seeds'], [77])
            self.assertEqual(controls['thresholds'], [4.,99.])
            self.assertEqual(controls['max_steps'], 150)

    def test_calibration_comparison_reports_different_reward_and_alphas(self):
        params, _ = load_experiment1_settings(ROOT)
        # Experiment settings can be revised independently. Build a compatible
        # calibration fixture instead of requiring two saved JSON files to match.
        cal = deepcopy(params)
        cal['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]],
                              'episode_length': 100}
        self.assertEqual(diagnostic.calibration_differences(params, {'parameters':cal}), [])
        incompatible = deepcopy(cal)
        incompatible['calibration']['parameter_pairs'] = [[5.,5.]]
        incompatible['reward_mode'] = 'shannon_demand_load_v1'
        report = diagnostic.calibration_differences(params, {'parameters':incompatible})
        fields = {r['Parameter'] for r in report}
        self.assertTrue({'alpha_1','alpha_7','reward_mode'}.issubset(fields))

    def test_diagnostic_has_no_independent_wlan_overrides(self):
        options = json.loads((ROOT/'Experiment 5/rapsova_diagnostic_parameters.json').read_text())
        self.assertNotIn('scenario_seed', options)
        self.assertNotIn('scenario_duration_seconds', options)
        self.assertNotIn('thresholds', options)
        nb = json.loads((ROOT/'Experiment 5/RAPSOVA_calibration_diagnostic.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']:''.join(c['source']) for c in nb['cells']}
        self.assertIn('load_experiment1_settings(PROJECT_ROOT)', cells['diagnostic-parameters'])
        self.assertIn('PROJECT_ROOT / "Experiment 1" / "Scenario"',cells['diagnostic-scenario'])
        self.assertNotIn('diagnostic.diagnostic_parameters(',cells['diagnostic-parameters'])


if __name__ == '__main__':
    unittest.main()
