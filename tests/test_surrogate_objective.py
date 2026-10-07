"""Small schedule fixtures: no scenario generation, calibration, or training."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiment_analysis.horizon_selection import count_triggering_events
from experiment_analysis.single_class import class_upload_times
from model_calibration import diagnostic, sr_diagnostic
from model_calibration.objective import SurrogateObjective, integer_horizons
from model_calibration.results_registry import class_key
from test_rapsova_calibration_diagnostic import fixture as rapsova_fixture
from test_sr_calibration_diagnostic import fixture as sr_fixture, constant_ou


ROOT = Path(__file__).resolve().parents[1]


def rap_inputs():
    calibration, scenario = rapsova_fixture()
    scenario['simulation_params']['sr_enabled'] = False
    scenario['subcontrollers_agents'].pop((9, 9, 9))
    scenario['decision_times_dict'][0.].remove((9, 9, 9))
    # Another class shares physical time with the first class, but has its own gate.
    other = (8, 0, 0)
    scenario['subcontrollers_agents'][other] = deepcopy(scenario['subcontrollers_agents'][0, 0, 0])
    scenario['subcontrollers_agents'][other].MDP_class = (3, 3)
    for t in (0., .5, 1., 2.):
        scenario['decision_times_dict'][t].append(other)
    horizons = dict.fromkeys(count_triggering_events(scenario), 0)
    horizons.update({(5, 3): 2, (3, 3): 1})
    sequences = {key: np.zeros(length) for key, length in horizons.items()}
    matrices = {class_key(key): calibration['Xi'] for key in ((5, 3), (3, 3))}
    return scenario, horizons, sequences, matrices


def multi_sr_inputs():
    scenario = sr_fixture(activity=True)
    params = scenario['simulation_params']
    params['channel_freqs'] = {'38': 5.19, '46': 5.23}
    params['sr_enabled'] = True
    # Two APs in one original WLAN, one on each channel. No positions are changed.
    scenario['APs'][1].central_freq = 5.23
    scenario['sr_agents'][1]['mdp_class'] = '46'
    scenario['sr_aggregation_round_times'] = [.08, .16, .24]
    for time in scenario['sr_aggregation_round_times']:
        scenario['decision_times_dict'].setdefault(time, [])
    horizons = dict.fromkeys(count_triggering_events(scenario), 0)
    horizons.update({'38': 2, '46': 1})
    sequences = {key: np.zeros(length) for key, length in horizons.items()}
    matrices = {'38': np.zeros((4, 4)), 46: np.zeros((4, 4))}
    sr_parameters = deepcopy(params)
    sr_parameters['calibration']['channels'] = 'all'
    return scenario, horizons, sequences, matrices, sr_parameters


class SurrogateObjectiveTests(unittest.TestCase):
    def expected_scope(self):
        notebook = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        scope = {'np': np}
        exec(compile(cells['expected-f-surrogate'], 'expected-f-surrogate', 'exec'), scope)
        return scope, cells

    def test_empirical_mean_preserves_equal_scenario_weights_and_shared_inputs(self):
        scope, _ = self.expected_scope()
        scenarios = [{'simulation_params': {}, 'metrics': pair, 'event_count': events}
                     for pair, events in (((0., 0.), 0), ((120., -3.), 1), ((60., -9.), 100))]
        sequences, matrices = {(5, 3): np.zeros(2)}, {(5, 3): np.eye(4)}
        for collection in (scenarios, dict(enumerate(scenarios)), iter(scenarios)):
            seen = []
            def predict(scenario, thresholds, xi):
                self.assertIs(thresholds, sequences)
                self.assertIs(xi, matrices)
                seen.append(scenario)
                return scenario['metrics']
            scope['F_surrogate'] = predict
            with redirect_stderr(io.StringIO()):
                actual = scope['expected_F_surrogate'](collection, sequences, matrices)
            self.assertEqual(actual, (60., -4.))
            self.assertIsInstance(actual, tuple)
            self.assertEqual([id(item) for item in seen], [id(item) for item in scenarios])

    def test_empirical_mean_rejects_empty_inputs_and_propagates_failures(self):
        scope, _ = self.expected_scope()
        scenario = {'simulation_params': {}}
        scope['F_surrogate'] = lambda *args: (0., 0.)
        with redirect_stderr(io.StringIO()):
            for empty in ([], {}, iter(())):
                with self.subTest(empty=type(empty)), self.assertRaisesRegex(ValueError, 'At least one scenario'):
                    scope['expected_F_surrogate'](empty, {}, {})
            with self.assertRaisesRegex(ValueError, 'not a single scenario'):
                scope['expected_F_surrogate'](scenario, {}, {})
            with self.assertRaisesRegex(TypeError, 'scenario object'):
                scope['expected_F_surrogate'](['file.pkl'], {}, {})
            for invalid in ((np.nan, 1.), (1., np.inf), (1.,)):
                scope['F_surrogate'] = lambda *args: invalid
                with self.assertRaisesRegex(ValueError, 'two finite metrics'):
                    scope['expected_F_surrogate']([scenario], {}, {})
            def failed(scenario, *args):
                if scenario.get('fail'):
                    raise ValueError('Missing Xi for this scenario')
                return (10., 2.)
            scope['F_surrogate'] = failed
            with self.assertRaisesRegex(ValueError, 'Missing Xi'):
                scope['expected_F_surrogate']([scenario, dict(scenario, fail=True)], {}, {})

    def test_expected_example_streams_recorded_scenarios_without_generation(self):
        import pandas as pd
        scope, cells = self.expected_scope()
        scope.update(Path=Path, pickle=pickle, pd=pd, display=lambda *args: None,
                     threshold_sequences={}, Xi_matrices={}, scenario_seeds=(42, 43))
        scope['F_surrogate'] = lambda scenario, *args: scenario['metrics']
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for seed, metrics in ((42, (10., -1.)), (43, (30., -5.))):
                paths[seed] = Path(tmp) / f'{seed}.pkl'
                with paths[seed].open('wb') as stream:
                    pickle.dump({'simulation_params': {}, 'metrics': metrics}, stream)
            scope['scenario_paths'] = paths
            with redirect_stderr(io.StringIO()):
                exec(compile(cells['expected-example-evaluate'], 'expected-example', 'exec'), scope)
            self.assertEqual(scope['expected_overhead'], 20.)
            self.assertEqual(scope['expected_negative_learning_performance'], -3.)
            self.assertEqual(len(list(scope['recorded_scenarios']())), 2)

    def test_rapsova_stops_at_exact_count_and_matches_original_metrics(self):
        scenario, horizons, sequences, matrices = rap_inputs()
        original = pickle.dumps(scenario)
        objective = SurrogateObjective(scenario, horizons, {}, seed=99)
        with patch.object(diagnostic, 'simulate_single_mdp_class', side_effect=AssertionError('No training')):
            actual = objective(sequences, matrices)
        prefix = objective.prefixes['(5, 3)']
        self.assertEqual(class_upload_times(prefix, (5, 3)), [2., 3.])
        self.assertEqual(max(prefix['decision_times_dict']), 3.)
        self.assertEqual(max(objective.prefixes['(3, 3)']['decision_times_dict']), 2.)
        expected = []
        for key in ('(5, 3)', '(3, 3)'):
            native = objective.classes[key]
            params = deepcopy(scenario['simulation_params'])
            params['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]]}
            expected.append(diagnostic.run_xi_prediction(
                objective.prefixes[key], {'target_class': native, 'Xi': matrices[key], 'parameters': params},
                threshold_sequence=sequences[native], seed=objective._seed(key), progress=False))
        np.testing.assert_allclose(actual, np.sum(expected, axis=0))
        self.assertEqual(pickle.dumps(scenario), original)
        self.assertEqual(objective(sequences, matrices), actual)
        self.assertEqual(objective.last_metrics_by_class[(2, 2)], (0, 0.))

    def test_short_scenario_uses_only_available_prefix_and_zero_horizons_need_no_xi(self):
        scenario, horizons, sequences, matrices = rap_inputs()
        horizons[(5, 3)] = 20
        sequences[(5, 3)] = np.zeros(20)
        objective = SurrogateObjective(scenario, horizons, {})
        objective(sequences, matrices)
        self.assertEqual(len(class_upload_times(objective.prefixes['(5, 3)'], (5, 3))), 5)
        zeros = dict.fromkeys(horizons, 0)
        objective = SurrogateObjective(scenario, zeros, {})
        with patch.object(diagnostic, 'run_xi_prediction', side_effect=AssertionError('No events')):
            self.assertEqual(objective({key: [] for key in zeros}, {}), (0, 0.))

    def test_validation_rejects_wrong_bounds_lengths_missing_matrices_before_prediction(self):
        scenario, horizons, sequences, matrices = rap_inputs()
        objective = SurrogateObjective(scenario, horizons, {})
        for invalid in ([1.01, 0.], [-.1, 0.], [np.nan, 0.], [0.], [True, False], [[0., 0.]]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'finite values in'):
                objective({**sequences, (5, 3): invalid}, matrices)
        with patch.object(objective, '_prepare', side_effect=AssertionError('Must validate first')):
            with self.assertRaisesRegex(ValueError, 'Missing calibrated Xi.*\\(3, 3\\).*\\(5, 3\\)'):
                objective(sequences, {})
            with self.assertRaisesRegex(ValueError, 'finite numeric 4x4'):
                objective(sequences, {**matrices, '(5, 3)': np.zeros((3, 4))})
        with self.assertRaisesRegex(ValueError, 'exactly every configured'):
            objective({(5, 3): [0., 0.]}, matrices)
        with self.assertRaisesRegex(ValueError, 'Duplicate aliases'):
            objective({**sequences, '(5, 3)': [0., 0.]}, matrices)
        with self.assertRaisesRegex(ValueError, 'fractional medians'):
            integer_horizons({(5, 3): 1.5})
        self.assertEqual(integer_horizons({(5, 3): 2., 38: 0}), {'(5, 3)': 2, '38': 0})

    def test_multichannel_sr_reuses_full_network_trace_and_limits_rounds_separately(self):
        scenario, horizons, sequences, matrices, params = multi_sr_inputs()
        original = pickle.dumps(scenario)
        objective = SurrogateObjective(scenario, horizons, params)
        shared_times = sorted(t for t in scenario['sr_decision_times_dict'] if t < .16)
        expected_trace = sr_diagnostic.build_activity_trace(scenario, shared_times, progress=False)
        with patch.object(sr_diagnostic, 'build_activity_trace', wraps=sr_diagnostic.build_activity_trace) as build, \
                patch.object(sr_diagnostic, 'simulate_rewards_from_xi', side_effect=constant_ou), \
                patch.object(sr_diagnostic, 'run_real', side_effect=AssertionError('No training')):
            actual = objective(sequences, matrices)
            self.assertEqual(build.call_count, 1)
            self.assertIs(build.call_args.args[0], scenario)
            self.assertEqual(objective(sequences, matrices), actual)
            self.assertEqual(build.call_count, 1)
            expected = []
            for channel, ap_id, slots in (('38', 0, 16), ('46', 1, 8)):
                trace = objective.traces[channel]
                self.assertEqual(trace['ids'], [ap_id])
                self.assertEqual(len(trace['times']), slots)
                for mask in ('active', 'traffic', 'boundary_active'):
                    np.testing.assert_array_equal(trace[mask], expected_trace[mask][:slots, [ap_id]])
                result = sr_diagnostic.run_prediction(
                    objective.prefixes[channel], np.zeros((4, 4)), sequences[channel], trace=trace,
                    seed=objective._seed(channel), progress=False, return_details=True)
                self.assertEqual(result['paper_metrics']['triggering_events'], horizons[channel])
                expected.append(result['metrics'])
            np.testing.assert_allclose(actual, np.sum(expected, axis=0))
        self.assertEqual(pickle.dumps(scenario), original)

    def test_sr_clock_mismatch_is_explicit(self):
        scenario, horizons, sequences, matrices, params = multi_sr_inputs()
        params['calibration']['Q'] *= 2
        with self.assertRaisesRegex(ValueError, 'must match the SR calibration'):
            SurrogateObjective(scenario, horizons, params)(sequences, matrices)

    def test_notebook_definition_uses_medians_loads_registry_and_reuses_preparation(self):
        notebook = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        self.assertIn('## Objective function', cells['objective-section'])
        self.assertEqual(len(cells), len(notebook['cells']))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
        scope = {}
        for name in ('setup', 'objective-imports', 'f-surrogate'):
            exec(compile(cells[name], name, 'exec'), scope)
        scope['display'] = lambda *args: None
        scenario, horizons, sequences, matrices = rap_inputs()
        scope['horizon_medians'] = horizons
        with tempfile.TemporaryDirectory() as tmp:
            scope['XI_PATH'] = Path(tmp) / 'calibration_results.json'
            scope['XI_PATH'].write_text(json.dumps({key: value.tolist() for key, value in matrices.items()}))
            with redirect_stdout(io.StringIO()):
                exec(compile(cells['objective-load-xi'], 'load-xi', 'exec'), scope)
            first = scope['F_surrogate'](scenario, sequences, scope['Xi_matrices'])
            engine = scope['_surrogate_objective']
            positive_metrics = engine(sequences, scope['Xi_matrices'])
            self.assertEqual(first, (positive_metrics[0], -positive_metrics[1]))
            self.assertLess(first[1], 0.)
            self.assertEqual(first, scope['F_surrogate'](scenario, sequences, scope['Xi_matrices']))
            self.assertIs(engine, scope['_surrogate_objective'])
            scope['SURROGATE_SEED'] += 1
            scope['F_surrogate'](scenario, sequences, scope['Xi_matrices'])
            self.assertIsNot(engine, scope['_surrogate_objective'])


if __name__ == '__main__':
    unittest.main()
