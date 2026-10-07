"""Notebook API and sequence parity, with stub rewards and no training/generation."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tqdm import tqdm

from DQA_architecture import DQA_Subcontroller
from experiment_analysis import single_class
from model_calibration import diagnostic as d
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from test_rapsova_calibration_diagnostic import fixture


ROOT = Path(__file__).resolve().parents[1]
REWARDS = [[10., 20.], [15., 25.], [40., 60.], [10., 20.], [60., 80.], [70., 70.]]


class ScriptedController(DQA_Subcontroller):
    """Exercise the real event loop/gate; never initialize or train an agent."""
    def initialize(self, update, *args, **kwargs):
        self.update = deepcopy(update)
        self.local_environment = SimpleNamespace()
        self.agent = SimpleNamespace(step_count=0)

    def interact(self, time):
        reward = REWARDS[self.identifier[1]][len(self.rewards_history)//self.episode_length]
        self.rewards_history.append(reward/self.episode_length)
        self.current_episode_rewards.append(reward/self.episode_length)
        if len(self.current_episode_rewards) == self.episode_length:
            self.cumulative_rewards_history.append(sum(self.current_episode_rewards))
            self.current_episode_rewards = []

    def get_local_update(self, omega=0):
        update = deepcopy(self.update)
        update[2] = self.compute_associated_value_strategy_2(omega)
        return update


def scripted_fixture():
    calibration, scenario = fixture()
    for key, agent in list(scenario['subcontrollers_agents'].items()):
        if tuple(agent.MDP_class) == (5, 3):
            scenario['subcontrollers_agents'][key] = ScriptedController(
                key, agent.first_decision_time, agent.upload_instant,
                agent.controlled_stas, agent.controlled_aps, agent.n_interactions,
                episode_length=agent.episode_length)
    scenario.update(sr_schedule_version=SR_SCHEDULE_VERSION, sr_decision_times_dict={},
                    Clusters={0: {i: {0: (list(range(5)), list(range(3)))} for i in range(6)}})
    return calibration, scenario


class SequenceDiagnosticTests(unittest.TestCase):
    def test_real_and_predicted_share_gate_batches_and_metrics(self):
        calibration, scenario = scripted_fixture()
        original = pickle.dumps(scenario)
        # The first event has two candidates: mean=15 and mean=20.
        # Both reject at threshold 20; the next threshold must be 0, not 100.
        sequence = [20., 0., 100., 0., 0.]
        self.assertEqual(single_class.class_upload_times(scenario, (5, 3)), [2.,3.,4.,5.,6.])
        with patch.object(single_class, 'NetworkSREnvironment') as radio:
            radio.return_value.dt = .01
            real = d.run_real_training(scenario, calibration, threshold_sequence=sequence,
                                       progress=False, return_details=True)
            radio.return_value.step.assert_not_called()
        with patch.object(d, 'simulate_rewards_from_xi',
                          side_effect=[{'paths': np.array([row])} for row in REWARDS]):
            predicted = d.run_xi_prediction(scenario, calibration, threshold_sequence=sequence,
                                           progress=False, return_details=True)
        self.assertEqual(real['metrics'], predicted['metrics'])
        self.assertEqual(real['uploads'], 2)
        self.assertGreater(real['metrics'][1], 0)
        self.assertEqual([r['upload_gate_passed'] for r in real['history']],
                         [False, False, True, False, True, False])
        self.assertEqual([r['upload_threshold'] for r in predicted['history']], [20,20,0,100,0,0])
        for actual, pred in zip(real['history'], predicted['history']):
            self.assertEqual(actual['Q_QDB_before_upload'], pred['Q_QDB_before_upload'])
            self.assertEqual(actual['Q_QDB_after_upload'], pred['Q_QDB_after_upload'])
        self.assertEqual(real['qdb_quality_history'], predicted['qdb_quality_history'])
        self.assertEqual(pickle.dumps(scenario), original)

    def test_sequence_validation_and_empty_prefix(self):
        calibration, scenario = fixture()
        bad = [0., '00000', [0.]*4, [0.]*6, [0.,0.,0.,0.,np.nan],
               [0.,0.,0.,0.,np.inf], [True]*5, np.zeros((5, 1))]
        for values in bad:
            with self.subTest(values=values), patch.object(d, 'make_q_network') as network:
                with self.assertRaises((ValueError, TypeError)):
                    d.run_xi_prediction(scenario, calibration, threshold_sequence=values, progress=False)
                network.assert_not_called()
        # There is no trigger in a prefix ending at time 1. No fallback is needed.
        end = sorted(scenario['decision_times_dict']).index(1.) + 1
        result = d.run_xi_prediction(scenario, calibration, threshold_sequence=[],
                                     max_steps=end, progress=False)
        self.assertEqual(result, (0, 0))
        finite = [-100., 0., 21., 200., 1e100]
        self.assertEqual(single_class.validate_class_sequence(scenario, (5,3), finite), tuple(finite))

    def test_constant_sequence_matches_constant_threshold(self):
        calibration, scenario = fixture()
        constant = d.run_xi_prediction(scenario, calibration, 40., progress=False, return_details=True)
        sequence = d.run_xi_prediction(scenario, calibration, threshold_sequence=[40.]*5,
                                       progress=False, return_details=True)
        self.assertEqual(constant['metrics'], sequence['metrics'])
        self.assertEqual(constant['qdb_quality_history'], sequence['qdb_quality_history'])

    def test_horizon_stops_at_h_plus_one_without_flushing_other_visits(self):
        calibration, scenario = scripted_fixture()
        original = pickle.dumps(scenario)
        prefix, cutoff = single_class.scenario_through_class_horizon(scenario, (5,3), 1)
        self.assertEqual(cutoff['triggering_events'], 2)
        self.assertEqual(cutoff['training_end_time'], 3.)
        self.assertEqual(single_class.class_upload_times(prefix, (5,3)), [2., 3.])
        self.assertEqual(list(prefix['decision_times_dict']),
                         [t for t in sorted(scenario['decision_times_dict']) if t <= 3.])
        with patch.object(single_class, 'NetworkSREnvironment') as radio, \
             patch.object(d, 'trange', side_effect=AssertionError('Do not create an extra bar')), \
             tqdm(total=cutoff['training_steps'], file=io.StringIO()) as bar:
            radio.return_value.dt = .01
            real = d.run_real_training(prefix, calibration, threshold_sequence=[0.,200.],
                                       progress_bar=bar, return_details=True)
            self.assertEqual(bar.n, cutoff['training_steps'])
        self.assertEqual(real['training_end_time'], 3.)
        self.assertEqual(real['training_steps'], cutoff['training_steps'])
        self.assertEqual(real['paper_metrics']['triggering_events'], 2)
        self.assertEqual(real['uploads'], 2)  # Both simultaneous first-event uploads count.
        self.assertEqual(real['paper_metrics']['truncated_visits_excluded'], 2)
        self.assertTrue(all(max(row['decision_times']) <= 3. for row in real['history']))
        # The predictor must see exactly the same completed/truncated visits.
        samples = iter(REWARDS)
        def simulate(xi, features, count, **kwargs):
            return {'paths': np.array([next(samples)[:count]])}
        with patch.object(d, 'simulate_rewards_from_xi', side_effect=simulate):
            predicted = d.run_xi_prediction(prefix, calibration, threshold_sequence=[0.,200.],
                                           progress=False, return_details=True)
        self.assertEqual(real['metrics'], predicted['metrics'])
        self.assertEqual(predicted['training_end_time'], 3.)
        self.assertEqual(pickle.dumps(scenario), original)

    def test_invalid_or_unreachable_horizon_fails_before_training(self):
        _, scenario = fixture()
        for value in (-1, True, 1.5, 5, 100):
            with self.subTest(value=value), self.assertRaises(ValueError):
                single_class.scenario_through_class_horizon(scenario, (5,3), value)
        prefix, cutoff = single_class.scenario_through_class_horizon(scenario, (5,3), 0)
        self.assertEqual(cutoff['triggering_events'], 1)
        self.assertEqual(single_class.class_upload_times(prefix, (5,3)), [2.])

    def test_external_bar_counts_completed_steps_and_labels_cached_results(self):
        calibration, scenario = fixture()
        prefix, cutoff = single_class.scenario_through_class_horizon(scenario, (5,3), 1)
        bars = []
        def execute(actual, target, **kwargs):
            steps = sorted(actual['decision_times_dict'])
            for i, t in enumerate(kwargs['progress'](steps)):
                self.assertEqual(bars[-1].n, i)  # Advance after this step, not before.
            return {'target_class': target, 'history': [], 'qdb_quality_history': [],
                    'qdb': SimpleNamespace(QDB={target: [({'weight': torch.zeros(2)}, 1.),0,0.,[]]}),
                    'training_steps': len(steps), 'training_end_time': steps[-1]}
        with tempfile.TemporaryDirectory() as cache, \
             patch.object(d, 'simulate_single_mdp_class', side_effect=execute) as engine:
            for i in range(2):
                with tqdm(total=cutoff['training_steps'], file=io.StringIO()) as bar:
                    bars.append(bar)
                    values = d.run_real_training(prefix, calibration, threshold_sequence=[0.,0.],
                                                  progress_bar=bar, cache_directory=cache)
                    self.assertEqual(values, (0,0))
                    self.assertEqual(bar.n, cutoff['training_steps'])
                    if i == 1:
                        self.assertIn('cached; no retraining', bar.postfix)
            engine.assert_called_once()


class NotebookFunctionsTests(unittest.TestCase):
    def setUp(self):
        self.nb = json.loads((ROOT/'Experiment 5/calibration_diagnostics.ipynb').read_text(encoding='utf-8'))
        self.cells = {c['id']: ''.join(c['source']) for c in self.nb['cells']}
        self.scope = {}
        for name in ('setup', 'calibration-definition', 'real-definition', 'predicted-definition'):
            exec(compile(self.cells[name], name, 'exec'), self.scope)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scope['RESULTS_DIR'] = Path(self.temp.name)/'Results'

    def test_examples_follow_each_definition_and_all_cells_compile(self):
        for i, c in enumerate(self.nb['cells']):
            if c['cell_type'] == 'code':
                # The user saves real results in existing cells; preserve them.
                # Only newly added heatmap sections must be left unexecuted.
                if c['id'].startswith('heatmap-'):
                    self.assertIsNone(c['execution_count'])
                    self.assertEqual(c['outputs'], [])
                compile(''.join(c['source']), c['id'], 'exec')
            if c['id'].endswith('-definition'):
                self.assertEqual(self.nb['cells'][i+1]['id'], c['id'].replace('-definition', '-test'))
        self.assertEqual((self.nb['nbformat'], self.nb['nbformat_minor']), (4, 5))
        self.assertEqual(len(self.cells), len(self.nb['cells']))
        self.assertEqual(self.nb['metadata']['kernelspec']['language'], 'python')

    def test_calibration_overrides_only_requested_controls_and_uses_live_defaults(self):
        params, controls = self.scope['_experiment_settings']()
        original = (ROOT/'Experiment 5/simulation_parameters.json').read_bytes()
        config = json.loads(original)
        path = Path(self.temp.name)/'parameters.json'
        path.write_text(json.dumps(config), encoding='utf-8')
        self.scope['PARAMETERS_PATH'] = path
        xi = np.eye(4)
        seen = []
        def calibrate(path, **kwargs):
            values = json.loads(path.read_text(encoding='utf-8'))
            seen.append(values)
            self.assertEqual(values['alpha_4'], params['alpha_4'])
            self.assertEqual(values['beta'], params['beta'])
            self.assertEqual(values['seed'], controls['scenario_seed'])
            self.assertEqual(values['calibration']['parameter_pairs'], [[params['alpha_1'],params['alpha_7']]])
            self.assertEqual(values['calibration']['classes'], [[3,3]])
            self.assertEqual((values['calibration']['beta_1'], values['calibration']['beta_2']), (2,3))
            return {(3,3): {'Xi': xi}}
        with patch.object(self.scope['rapsova'], 'run_calibration', side_effect=calibrate):
            actual = self.scope['calibration'](2,3,(3,3))
            np.testing.assert_array_equal(actual, xi)
            self.assertIsNot(actual, xi)
            config['calibration']['beta_3'] += 1
            path.write_text(json.dumps(config), encoding='utf-8')
            self.scope['calibration'](2,3,(3,3))
        self.assertEqual(seen[1]['calibration']['beta_3'], seen[0]['calibration']['beta_3']+1)
        self.assertEqual((ROOT/'Experiment 5/simulation_parameters.json').read_bytes(), original)

    def test_functions_pass_the_actual_scenario_sequence_and_explicit_xi(self):
        calibration, scenario = fixture()
        sequence = [0., 200., 0., 200., 0.]
        with patch.object(d, 'run_real_training', return_value=(1234, 2.5)) as real:
            self.assertEqual(self.scope['F'](scenario,(5,3),sequence), (1234,2.5))
            self.assertIs(real.call_args.args[0], scenario)
            self.assertEqual(real.call_args.kwargs['threshold_sequence'], tuple(sequence))
            self.assertIsNone(real.call_args.kwargs['max_steps'])
        with patch.object(d, 'run_xi_prediction', return_value=(4321, 1.5)) as predicted:
            self.assertEqual(self.scope['F_pred'](scenario,(5,3),calibration['Xi'],sequence), (4321,1.5))
            self.assertIs(predicted.call_args.args[0], scenario)
            np.testing.assert_array_equal(predicted.call_args.args[1]['Xi'], calibration['Xi'])
            self.assertEqual(predicted.call_args.kwargs['threshold_sequence'], tuple(sequence))
        with patch.object(d, 'simulate_single_mdp_class', side_effect=AssertionError('Prediction cannot train')):
            values = self.scope['F_pred'](scenario,(5,3),calibration['Xi'],sequence)
            self.assertEqual(len(values), 2)
            self.assertTrue(np.isfinite(values).all())

    def prepare_sobol_batch(self):
        calibration, scenario = fixture()
        self.scope.update(scenario=scenario, MDP_CLASS=(5, 3), Xi=calibration['Xi'],
                          display=lambda *args: None)
        with redirect_stdout(io.StringIO()):
            # The synthetic fixture has five triggers; use H=2 to check truncation.
            source = self.cells['evaluations-sobol'].replace('HORIZON = 10', 'HORIZON = 2')
            exec(compile(source, 'evaluations-sobol', 'exec'), self.scope)
        # Suppress only test progress; the notebook uses real trange bars.
        self.bars = []
        def make_bar(**kwargs):
            bar = tqdm(file=io.StringIO(), **kwargs)
            self.bars.append(bar)
            return bar
        self.scope['tqdm'] = make_bar
        return self.scope['EVALUATION_SCENARIO']

    def test_sobol_has_ten_reproducible_sequences_with_one_coordinate_per_trigger(self):
        self.prepare_sobol_batch()
        first = self.scope['threshold_sequences'].copy()
        self.assertEqual(first.shape, (10, 3))  # H=2: exactly three triggers.
        self.assertTrue(np.all((first >= 0) & (first <= 1)))
        self.assertEqual(len(np.unique(first, axis=0)), 10)
        self.assertTrue(np.all(np.ptp(first, axis=0) > 0))
        self.prepare_sobol_batch()
        np.testing.assert_array_equal(first, self.scope['threshold_sequences'])

    def test_batch_calls_both_functions_on_identical_inputs_and_computes_rmspe(self):
        scenario = self.prepare_sobol_batch()
        real_calls, predicted_calls = [], []
        xi = self.scope['Xi'].copy()

        def real(actual, pair, sequence, *, progress_bar):
            self.assertIs(actual, scenario)
            self.assertEqual(pair, (5, 3))
            self.assertIs(progress_bar, self.bars[-1])
            self.assertEqual(progress_bar.n, 0)
            self.assertEqual(progress_bar.total, len(scenario['decision_times_dict']))
            self.assertIn('cache lookup / setup', progress_bar.postfix)
            real_calls.append(sequence)
            i = len(real_calls)
            return 100. * i, float(i)

        def predicted(actual, pair, matrix, sequence, *, progress):
            self.assertIs(actual, scenario)
            self.assertEqual(pair, (5, 3))
            self.assertFalse(progress)
            np.testing.assert_array_equal(matrix, xi)
            predicted_calls.append(sequence)
            i = len(predicted_calls)
            return 110. * i, .8 * i

        self.scope.update(F=real, F_pred=predicted)
        for name in ('evaluations-batch', 'evaluations-error-test'):
            exec(compile(self.cells[name], name, 'exec'), self.scope)
        self.assertEqual(len(real_calls), 10)
        self.assertEqual(real_calls, predicted_calls)
        self.assertEqual(len(self.bars), 10)
        self.assertEqual([bar.desc for bar in self.bars],
                         [f'Sobol {i}/10 training' for i in range(1,11)])
        np.testing.assert_array_equal(real_calls, self.scope['threshold_sequences'])
        self.assertEqual(self.scope['evaluation_batch'].shape, (10, 4))
        errors = self.scope['rmspe_results']
        self.assertAlmostEqual(errors['Uplink overhead']['rmspe_percent'], 10.)
        self.assertAlmostEqual(errors['Learning performance']['rmspe_percent'], 20.)
        self.assertAlmostEqual(errors['Combined (both metrics)']['rmspe_percent'],
                               100*np.sqrt((.1**2+.2**2)/2))
        self.assertEqual(errors['Combined (both metrics)']['valid_pairs'], 20)

    def test_batch_error_reports_zeros_and_rejects_incomplete_evaluations(self):
        self.prepare_sobol_batch()
        real = np.column_stack([np.zeros(10), np.arange(10.)])
        predicted = np.column_stack([np.ones(10), 1.1*np.arange(10.)])
        self.scope.update(evaluation_batch=self.scope['pd'].DataFrame(),
                          real_evaluations=real, predicted_evaluations=predicted)
        source = compile(self.cells['evaluations-error-test'], 'evaluations-error-test', 'exec')
        exec(source, self.scope)
        errors = self.scope['rmspe_results']
        self.assertTrue(np.isnan(errors['Uplink overhead']['rmspe_percent']))
        self.assertEqual(errors['Uplink overhead']['zero_reference_pairs'], 10)
        self.assertEqual(errors['Combined (both metrics)']['valid_pairs'], 9)
        self.assertEqual(errors['Combined (both metrics)']['zero_reference_pairs'], 11)
        self.assertAlmostEqual(errors['Combined (both metrics)']['rmspe_percent'], 10.)
        predicted[2, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Complete the paired-evaluation'):
            exec(source, self.scope)

    def test_invalid_sobol_design_stops_before_training(self):
        self.prepare_sobol_batch()
        self.scope['threshold_sequences'][0, 0] = 1.01
        with patch.dict(self.scope, F=lambda *args: self.fail('Must validate before training')):
            with self.assertRaisesRegex(ValueError, r'values in \[0, 1\]'):
                exec(compile(self.cells['evaluations-batch'], 'evaluations-batch', 'exec'), self.scope)

    def test_changed_horizon_requires_resampling_before_any_training(self):
        self.prepare_sobol_batch()
        self.scope['HORIZON'] = 1
        with patch.dict(self.scope, F=lambda *args: self.fail('Must validate before training')):
            with self.assertRaisesRegex(ValueError, 'HORIZON or the selected class changed'):
                exec(compile(self.cells['evaluations-batch'], 'evaluations-batch', 'exec'), self.scope)

    def prepare_parameter_investigation(self, *, depths=None, breadths=None):
        scenario = self.prepare_sobol_batch()
        index = np.arange(1., 11.)
        self.scope.update(
            sequences_for_batch=self.scope['threshold_sequences'].copy(),
            real_evaluations=np.column_stack([100.*index, index]),
            evaluation_batch=self.scope['pd'].DataFrame(index=index),
            F=lambda *args, **kwargs: self.fail('The parameter grid must not rerun real training'),
        )
        exec(compile(self.cells['investigation-controls'], 'investigation-controls', 'exec'), self.scope)
        if depths is not None:
            self.scope['depth_values'] = np.asarray(depths)
        if breadths is not None:
            self.scope['breadth_values'] = np.asarray(breadths)
        exec(compile(self.cells['investigation-prepare'], 'investigation-prepare', 'exec'), self.scope)
        self.scope['trange'] = lambda n, **kwargs: range(n)
        return scenario

    def test_parameter_grid_calibrates_twenty_matrices_and_predicts_two_hundred_pairs(self):
        scenario = self.prepare_parameter_investigation()
        np.testing.assert_array_equal(self.scope['depth_values'], np.arange(5,10))
        np.testing.assert_array_equal(self.scope['breadth_values'], [1,5,9,13])
        self.assertEqual(self.scope['Sobol_evaluations'], 10)
        original_xi = self.scope['Xi'].copy()
        calibration_calls, prediction_calls = [], []

        def calibrate(breadth, depth, pair):
            self.assertIs(type(breadth), int)  # numpy integers cannot enter JSON snapshots.
            self.assertIs(type(depth), int)
            self.assertEqual(pair, (5,3))
            calibration_calls.append((depth,breadth))
            matrix = np.zeros((4,4))
            matrix[0,:2] = [depth,breadth]
            return matrix

        def predict(actual, pair, matrix, sequence, *, progress):
            self.assertIs(actual, scenario)
            self.assertEqual(pair, (5,3))
            self.assertFalse(progress)
            depth, breadth = matrix[0,:2]
            prediction_calls.append((depth,breadth))
            matches = np.flatnonzero(np.all(self.scope['investigation_sequences'] == sequence, axis=1))
            self.assertEqual(len(matches), 1)
            return self.scope['investigation_real'][matches[0]] * (1 + np.array([depth,breadth])/100)

        self.scope.update(calibration=calibrate, F_pred=predict)
        for name in ('investigation-calibration', 'investigation-predictions'):
            exec(compile(self.cells[name], name, 'exec'), self.scope)
        expected = {(d,b) for d in range(5,10) for b in (1,5,9,13)}
        self.assertEqual(set(calibration_calls), expected)
        self.assertEqual(len(calibration_calls), 20)
        self.assertEqual(len(prediction_calls), 200)
        self.assertEqual(set(self.scope['Xi_by_depth_breadth']), expected)
        self.assertEqual(set(self.scope['rmspe_by_depth_breadth']), expected)
        np.testing.assert_array_equal(self.scope['Xi'], original_xi)
        for d,b in expected:
            errors = self.scope['rmspe_by_depth_breadth'][d,b]
            self.assertAlmostEqual(errors['Overhead']['rmspe_percent'], d)
            self.assertAlmostEqual(errors['Learning performance']['rmspe_percent'], b)
            self.assertAlmostEqual(errors['Combined']['rmspe_percent'], np.sqrt((d*d+b*b)/2))
            self.assertEqual(errors['Combined']['valid_pairs'], 20)
        self.assertTrue(self.scope['investigation_results']['Status'].eq('evaluated').all())

        import matplotlib
        matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt
        with patch.object(plt, 'show'):
            exec(compile(self.cells['investigation-heatmaps'], 'investigation-heatmaps', 'exec'), self.scope)
        figure = self.scope['investigation_figure']
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()
        self.assertEqual(len(figure.axes), 4)  # Three panels and their shared colorbar.
        frame = self.scope['investigation_heatmaps']['Uplink overhead']
        self.assertEqual(frame.index.tolist(), list(range(5,10)))
        self.assertEqual(frame.columns.tolist(), [1,5,9,13])
        self.assertAlmostEqual(frame.loc[5,13], 5.)
        self.assertAlmostEqual(self.scope['investigation_heatmaps']['Learning performance'].loc[5,13], 13.)

    def test_investigation_keeps_invalid_failed_pairs_out_of_rmspe(self):
        self.prepare_parameter_investigation(depths=[0,1,5], breadths=[1,5])
        calls = []
        def calibrate(breadth, depth, pair):
            calls.append((depth,breadth))
            if breadth == 1:
                raise RuntimeError('Synthetic OU fit failure')
            return np.eye(4)
        self.scope.update(calibration=calibrate, F_pred=lambda *args, **kwargs: (1.,np.nan))
        for name in ('investigation-calibration', 'investigation-predictions'):
            exec(compile(self.cells[name], name, 'exec'), self.scope)
        self.assertEqual(calls, [(5,1),(5,5)])
        records = self.scope['investigation_records']
        self.assertEqual(records[0,1]['Status'], 'invalid')
        self.assertEqual(records[1,5]['Status'], 'invalid')
        self.assertEqual(records[5,1]['Status'], 'calibration failed')
        self.assertIn('Synthetic OU', records[5,1]['Detail'])
        self.assertEqual(records[5,5]['Status'], 'prediction failed')
        self.assertTrue(np.isnan(records[5,5]['Combined RMSPE (%)']))
        self.assertEqual(self.scope['rmspe_by_depth_breadth'], {})

    def test_investigation_requires_complete_matching_real_batch(self):
        self.prepare_parameter_investigation()
        source = compile(self.cells['investigation-prepare'], 'investigation-prepare', 'exec')
        self.scope['Sobol_evaluations'] = 11
        with self.assertRaisesRegex(ValueError, 'Complete the real Sobol batch'):
            exec(source, self.scope)
        self.scope['Sobol_evaluations'] = 10
        self.scope['threshold_sequences'][0,0] = .99
        with self.assertRaisesRegex(ValueError, 'evaluation design changed'):
            exec(source, self.scope)


if __name__ == '__main__':
    unittest.main()
