"""Saved Experiment 1 settings and exact code parity; no experiment execution."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from experiment_analysis import single_class
from experiment_analysis.experiment1_settings import load_experiment1_settings
from model_calibration import diagnostic

ROOT = Path(__file__).resolve().parents[1]


class Experiment1DiagnosticParityTests(unittest.TestCase):
    def test_simulator_and_cache_definitions_equal_experiment1(self):
        nb = json.loads((ROOT/'Experiment 1/Experiment_1.ipynb').read_text(encoding='utf-8'))
        definitions = {}
        for cell in nb['cells']:
            if cell.get('id') in ('exp1-training-implementation', 'exp1-scenario-cache'):
                definitions.update({n.name: n for n in ast.parse(''.join(cell['source'])).body
                                    if isinstance(n, ast.FunctionDef)})
        self.assertGreaterEqual(len(definitions), 5)
        for name, node in definitions.items():
            shared = ast.parse(inspect.getsource(getattr(single_class, name))).body[0]
            if name == 'simulate_single_mdp_class':
                # Only the new opt-in sequence path may differ. The default
                # argument and all constant-threshold code remain identical.
                self.assertEqual(shared.args.kwonlyargs[-1].arg, 'threshold_sequence')
                self.assertIsNone(shared.args.kw_defaults[-1].value)
                shared.args.kwonlyargs.pop()
                shared.args.kw_defaults.pop()
                sequence_guard = ast.dump(ast.parse('threshold_sequence is not None', mode='eval').body)
                extension = [n for n in shared.body if isinstance(n, ast.If)
                             and ast.dump(n.test) == sequence_guard]
                self.assertEqual(len(extension), 2)
                shared.body = [n for n in shared.body if n not in extension]
            self.assertEqual(ast.dump(shared), ast.dump(node), name)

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

    def test_calibration_setup_now_matches_effective_experiment1_reward_and_alphas(self):
        params, _ = load_experiment1_settings(ROOT)
        cal = diagnostic.load_parameters(ROOT/'Model calibration/simulation_parameters.json')
        self.assertEqual(diagnostic.calibration_differences(params, {'parameters':cal}), [])
        self.assertEqual(cal['calibration']['parameter_pairs'], [[params['alpha_1'],params['alpha_7']]])
        self.assertEqual(cal['reward_mode'], params.get('reward_mode','legacy'))
        incompatible = deepcopy(cal)
        incompatible['calibration']['parameter_pairs'] = [[5.,5.]]
        incompatible['reward_mode'] = 'shannon_demand_load_v1'
        report = diagnostic.calibration_differences(params, {'parameters':incompatible})
        fields = {r['Parameter'] for r in report}
        self.assertTrue({'alpha_1','alpha_7','reward_mode'}.issubset(fields))

    def test_diagnostic_has_no_independent_wlan_overrides(self):
        options = json.loads((ROOT/'Model calibration/rapsova_diagnostic_parameters.json').read_text())
        self.assertNotIn('scenario_seed', options)
        self.assertNotIn('scenario_duration_seconds', options)
        self.assertNotIn('thresholds', options)
        nb = json.loads((ROOT/'Model calibration/RAPSOVA_calibration_diagnostic.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']:''.join(c['source']) for c in nb['cells']}
        self.assertIn('load_experiment1_settings(PROJECT_ROOT)', cells['diagnostic-parameters'])
        self.assertIn('PROJECT_ROOT / "Experiment 1" / "Scenario"',cells['diagnostic-scenario'])
        self.assertNotIn('diagnostic.diagnostic_parameters(',cells['diagnostic-parameters'])


if __name__ == '__main__':
    unittest.main()
