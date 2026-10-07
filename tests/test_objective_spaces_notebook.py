"""Experiment 4 notebook wiring; synthetic matrices/metrics, no WLAN experiments."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from model_calibration import diagnostic, sr_diagnostic
from test_rapsova_calibration_diagnostic import fixture

ROOT = Path(__file__).resolve().parents[1]


class ObjectiveSpacesTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads((ROOT/'Experiment 4/objective_spaces.ipynb').read_text(encoding='utf-8'))
        self.cells = {cell['id']: ''.join(cell['source']) for cell in self.notebook['cells']}
        self.scope = {}
        for name in ('setup', 'f-pred'):
            exec(compile(self.cells[name], name, 'exec'), self.scope)
        self.scope['display'] = lambda *args: None
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scope['XI_PATH'] = Path(self.temp.name)/'calibration_results.json'
        self.scope['PARAMETERS_PATH'] = Path(self.temp.name)/'simulation_parameters.json'
        values = json.loads((ROOT/'Experiment 4/simulation_parameters.json').read_text(encoding='utf-8'))
        # The editable project JSON is not a fixed test fixture.
        values['experiment']['horizon'] = 10
        values['experiment']['pareto_fronts']['realizations_per_sequence'] = 2
        self.scope['PARAMETERS_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.scope['SCENARIO_SUMMARY_PATH'] = Path(self.temp.name)/'scenario_setup.json'
        self.scope['PARETO_RESULTS_DIR'] = Path(self.temp.name)/'fronts'
        self.run_cell('controls')

    def run_cell(self, name):
        with redirect_stdout(io.StringIO()):
            exec(compile(self.cells[name], name, 'exec'), self.scope)

    def load_synthetic_matrices(self):
        classes = self.scope['CLASSES']
        values = {self.scope['results_registry'].class_key(key): np.full((4, 4), i+1.).tolist()
                  for i, key in enumerate(classes)}
        self.scope['XI_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.run_cell('load-xi')
        self.run_cell('sobol')
        return values

    def test_setup_refreshes_a_cached_module_missing_the_new_helper(self):
        from importlib import reload
        from experiment_analysis import objective_space_settings
        # Reproduce a kernel that imported the module before this function existed.
        del objective_space_settings.actual_threshold_sequence
        try:
            self.run_cell('setup')
            np.testing.assert_array_equal(
                self.scope['actual_threshold_sequence']([0., 1.], (5,3)), [0., 225.])
        finally:
            reload(objective_space_settings)

    def test_notebook_defaults_syntax_and_changed_cells_are_unexecuted(self):
        self.assertEqual(len(self.cells), len(self.notebook['cells']))
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                if cell['id'] in ('controls', 'sobol', 'f-pred', 'evaluate', 'plots', 'coverage'):
                    self.assertIsNone(cell['execution_count'])
                    self.assertEqual(cell['outputs'], [])
        self.assertEqual(self.scope['CLASSES'], ((3,3),(5,3),(8,3),'38'))
        self.assertEqual(self.scope['N_SOBOL_POINTS'], 100)
        self.assertEqual(self.scope['HORIZON'], 10)
        self.assertEqual(self.scope['THRESHOLD_BOUNDS'], (0.,1.))

    def test_registry_is_required_and_reread_without_fabricating_matrices(self):
        self.scope['Xi_by_class'] = {(5,3): np.eye(4)}
        with self.assertRaisesRegex(ValueError, 'no calibrated RAPSOVA matrix'):
            self.run_cell('load-xi')
        self.assertEqual(self.scope['Xi_by_class'], {})
        values = self.load_synthetic_matrices()
        for key, matrix in self.scope['Xi_by_class'].items():
            np.testing.assert_array_equal(matrix, values[self.scope['results_registry'].class_key(key)])
        values['38'] = np.full((4,4),9.).tolist()
        self.scope['XI_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.run_cell('load-xi')
        np.testing.assert_array_equal(self.scope['Xi_by_class']['38'], values['38'])

    def test_missing_xi_uses_saved_donor_until_exact_matrix_is_exported(self):
        values = self.load_synthetic_matrices()
        del values['(8, 3)']
        original = json.dumps(values)
        self.scope['XI_PATH'].write_text(original, encoding='utf-8')
        self.run_cell('load-xi')
        self.assertEqual(self.scope['Xi_sources'][(8, 3)], '(5, 3)')
        np.testing.assert_array_equal(self.scope['Xi_by_class'][(8, 3)], values['(5, 3)'])
        self.assertEqual(self.scope['XI_PATH'].read_text(encoding='utf-8'), original)
        values['(8, 3)'] = np.full((4, 4), 8.).tolist()
        self.scope['XI_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.run_cell('load-xi')
        self.assertEqual(self.scope['Xi_sources'][(8, 3)], '(8, 3)')
        np.testing.assert_array_equal(self.scope['Xi_by_class'][(8, 3)], values['(8, 3)'])
        del values['38']
        self.scope['XI_PATH'].write_text(json.dumps(values), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'channel 38.*missing'):
            self.run_cell('load-xi')
        self.assertEqual(self.scope['Xi_by_class'], {})
        self.assertEqual(self.scope['Xi_sources'], {})

    def test_sobol_is_one_reproducible_100_by_11_design(self):
        self.load_synthetic_matrices()
        actual = self.scope['threshold_sequences'].copy()
        self.assertEqual(actual.shape, (100,11))
        self.assertTrue(((actual>=0)&(actual<=1)).all())
        self.assertEqual(len(np.unique(actual,axis=0)),100)
        self.run_cell('sobol')
        np.testing.assert_array_equal(actual,self.scope['threshold_sequences'])
        self.scope['THRESHOLD_BOUNDS']=(.2,.8)
        self.run_cell('sobol')
        np.testing.assert_allclose(self.scope['threshold_sequences'], .2+.6*actual)

    def test_actual_threshold_ranges_follow_receiving_class_and_keep_sobol_design(self):
        self.load_synthetic_matrices()
        normalized = self.scope['threshold_sequences'].copy()
        for key, scale in (((3,3),135.), ((5,3),225.), ((8,3),360.), ('38',10.)):
            np.testing.assert_allclose(self.scope['actual_threshold_sequences_by_class'][key],
                                       normalized * scale)
        np.testing.assert_array_equal(self.scope['threshold_sequences'], normalized)
        convert = self.scope['actual_threshold_sequence']
        np.testing.assert_array_equal(convert([0., .5, 1.], (8,3)), [0., 180., 360.])
        np.testing.assert_array_equal(convert([0., .5, 1.], '38'), [0., 5., 10.])
        with self.assertRaisesRegex(ValueError, 'Normalized threshold'):
            convert([0., 10.], '38')

    def test_dispatch_reuses_existing_predictors_with_matching_class_xi_and_seed(self):
        calibration, scenario = fixture()
        xi = calibration['Xi']
        sequence = [0., .25, .5, .75, 1.]
        with patch.object(diagnostic,'run_xi_prediction',return_value=(123.,4.)) as prediction:
            actual = self.scope['F_pred'](scenario,(5,3),xi,sequence,seed=18,fixed_cca_dbm=-62.)
        self.assertEqual(actual,(123.,4.))
        self.assertIs(prediction.call_args.args[0],scenario)
        self.assertEqual(prediction.call_args.args[1]['target_class'],(5,3))
        np.testing.assert_array_equal(prediction.call_args.args[1]['Xi'],xi)
        self.assertEqual(prediction.call_args.kwargs['threshold_sequence'],tuple(225*np.asarray(sequence)))
        self.assertEqual(prediction.call_args.kwargs['seed'],18)
        self.assertEqual(prediction.call_args.kwargs['fixed_cca_dbm'],-62.)
        sr_scenario={'simulation_params':{'radio_backend':'python','channel_freqs':{'38':5.19}}}
        trace=object()
        with patch.object(sr_diagnostic,'run_prediction',return_value=(456.,7.)) as sr_prediction:
            self.assertEqual(self.scope['F_pred'](sr_scenario,'38',xi,sequence,sr_trace=trace),(456.,7.))
            self.assertIs(sr_prediction.call_args.kwargs['trace'],trace)
            self.assertIs(sr_prediction.call_args.args[0],sr_scenario)
            np.testing.assert_array_equal(sr_prediction.call_args.args[2], 10*np.asarray(sequence))
            with self.assertRaisesRegex(ValueError,'requested channel'):
                self.scope['F_pred'](sr_scenario,'46',xi,sequence)

    def test_normalized_sequence_changes_real_predictor_upload_decisions(self):
        calibration, scenario = fixture()
        with patch.object(diagnostic, 'simulate_single_mdp_class',
                          side_effect=AssertionError('Must not train')):
            low = self.scope['F_pred'](scenario, (5,3), calibration['Xi'], [0.]*5)
            high = self.scope['F_pred'](scenario, (5,3), calibration['Xi'], [1.]*5)
        self.assertGreater(low[0], high[0])
        self.assertEqual(high[0], 0.)

    def test_coverage_exposes_visits_without_completed_episodes(self):
        _, scenario = fixture()
        for agent in scenario['subcontrollers_agents'].values():
            if tuple(agent.MDP_class) == (5,3):
                agent.episode_length = 100
        self.scope.update(RAPSOVA_CLASSES=((5,3),), scenarios={(5,3):scenario})
        self.run_cell('coverage')
        coverage = self.scope['coverage_by_class'][(5,3)]
        self.assertGreater(coverage['triggering_events'], 0)
        self.assertEqual(coverage['completed_episodes'], 0)

    def prepare_fake_scenarios(self):
        self.load_synthetic_matrices()
        seen=[]
        def load(params,seed,pair,folder):
            seen.append((params,seed,pair,folder))
            path = Path(self.temp.name)/str(len(seen))/'fake.pkl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture metadata only')
            return {'simulation_params':params}, path
        def cutoff(scenario,mdp,horizon):
            self.assertEqual(horizon,10)
            return scenario,dict(triggering_events=11,training_steps=23,training_end_time=100.)
        self.scope['load_or_generate_experiment_scenario']=load
        self.scope['scenario_through_class_horizon']=cutoff
        with patch.object(sr_diagnostic,'through_horizon',side_effect=cutoff), \
                patch.object(sr_diagnostic,'build_trace',return_value='prepared trace'):
            self.run_cell('rapsova-scenarios')
            self.run_cell('sr-scenario')
        self.assertEqual(len(seen),4)
        self.assertEqual(seen[2][0]['controller_capacity'][0],8)
        self.assertEqual(self.scope['architectures_by_class'],{(3,3):'DQN',(5,3):'DQA',(8,3):'AQL'})
        return seen

    def test_json_edits_reach_scenario_inputs_and_stale_evaluation_is_rejected(self):
        values = json.loads(self.scope['PARAMETERS_PATH'].read_text(encoding='utf-8'))
        values['rapsova'].update(N_APs=12, alpha_4=8., simulation_time_horizon=500.)
        values['spatial_reuse'].update(alpha_7=7., simulation_time_horizon=220.)
        self.scope['PARAMETERS_PATH'].write_text(json.dumps(values), encoding='utf-8')
        # Physical edits are reread by preparation even without rerunning controls.
        seen = self.prepare_fake_scenarios()
        for params, seed, _, _ in seen[:3]:
            self.assertEqual((params['N_APs'], params['alpha_4']), (12, 8.))
            self.assertEqual(params['simulation_time_horizon'], 500.)
            self.assertEqual(seed, 42)
        self.assertEqual(seen[3][0]['alpha_7'], 7.)
        self.assertEqual(seen[3][0]['calibration']['parameter_pairs'], [[5., 7.]])
        self.assertEqual(seen[3][0]['simulation_time_horizon'], 220.)
        values['rapsova']['alpha_4'] = 9.
        self.scope['PARAMETERS_PATH'].write_text(json.dumps(values), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'JSON settings changed'):
            self.run_cell('evaluate')

    def test_json_controls_and_actual_scenario_summary(self):
        values = json.loads(self.scope['PARAMETERS_PATH'].read_text(encoding='utf-8'))
        values['experiment'].update(n_sobol_points=8, sobol_seed=999, prediction_seed=17)
        self.scope['PARAMETERS_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.run_cell('controls')
        self.assertEqual(self.scope['N_SOBOL_POINTS'], 8)
        self.assertEqual(self.scope['SOBOL_SEED'], 999)
        self.assertEqual(self.scope['PREDICTION_SEED'], 17)
        self.prepare_fake_scenarios()
        self.run_cell('scenario-summary')
        summary = json.loads(self.scope['SCENARIO_SUMMARY_PATH'].read_text(encoding='utf-8'))
        self.assertEqual(summary['experiment']['n_sobol_points'], 8)
        self.assertEqual(set(summary['classes']), {'(3, 3)', '(5, 3)', '(8, 3)', '38'})
        for key, data in summary['classes'].items():
            self.assertEqual(data['scenario_seed'], 42)
            self.assertEqual(data['evaluation_cutoff']['triggering_events'], 11)
            self.assertTrue(data['scenario_file'].endswith('fake.pkl'))
        self.assertEqual(summary['classes']['(8, 3)']['simulation_parameters']['controller_capacity'], [8, 3])
        self.assertEqual(summary['classes']['38']['simulation_parameters']['alpha_1'], 5.)

    def test_sr_duration_automatically_covers_rounds_without_rewriting_json(self):
        values = json.loads(self.scope['PARAMETERS_PATH'].read_text(encoding='utf-8'))
        values['experiment']['horizon'] = 50
        values['spatial_reuse']['simulation_time_horizon'] = 100.
        original = json.dumps(values)
        self.scope['PARAMETERS_PATH'].write_text(original, encoding='utf-8')
        self.run_cell('controls')
        self.assertEqual(self.scope['HORIZON'], 50)
        self.assertEqual(self.scope['experiment_setup']['spatial_reuse']['simulation_time_horizon'], 510.)
        self.assertEqual(self.scope['PARAMETERS_PATH'].read_text(encoding='utf-8'), original)
        values['spatial_reuse']['simulation_time_horizon'] = 1000.
        self.scope['PARAMETERS_PATH'].write_text(json.dumps(values), encoding='utf-8')
        self.run_cell('controls')
        self.assertEqual(self.scope['experiment_setup']['spatial_reuse']['simulation_time_horizon'], 1000.)

    def test_repeated_batches_store_realizations_and_render_four_minimization_fronts(self):
        self.prepare_fake_scenarios()
        sequences=self.scope['threshold_sequences'].copy()
        calls=[];bars=[];seeds=[]
        def predict(scenario,mdp,xi,sequence,**kwargs):
            self.assertIs(scenario,self.scope['scenarios'][mdp])
            np.testing.assert_array_equal(xi,self.scope['Xi_by_class'][mdp])
            seeds.append(kwargs['seed'])
            self.assertFalse(kwargs['progress'])
            self.assertEqual(kwargs['threshold_scaling'], {'rapsova_per_sta_ap':15., 'sr':10.})
            self.assertEqual(kwargs['sr_trace'],'prepared trace' if mdp=='38' else None)
            calls.append((mdp,sequence))
            return 1000.*(1+sum(sequence)),sum(sequence)/2.
        def bar(n,**kwargs):
            bars.append((n,kwargs));return range(n)
        self.scope.update(F_pred=predict)
        with patch('tqdm.trange', side_effect=bar):
            self.run_cell('evaluate')
        self.assertEqual(len(calls),800)
        self.assertEqual(len(set(seeds)),800)
        self.assertEqual([x[0] for x in bars],[200]*4)
        for key in self.scope['CLASSES']:
            np.testing.assert_array_equal([s for mdp,s in calls if mdp==key],np.repeat(sequences,2,axis=0))
            self.assertEqual(self.scope['measurements_by_class'][key].shape,(100,2))
            self.assertEqual(self.scope['measurement_tables'][key].shape,(100,2))
            self.assertEqual(self.scope['realizations_by_class'][key].shape,(100,2,2))
        import matplotlib
        matplotlib.use('Agg',force=True)
        plt=self.scope['plt']
        with patch.object(plt,'show') as show:
            self.run_cell('plots')
            self.assertEqual(show.call_count,4)
        for key,fig in self.scope['objective_figures'].items():
            self.addCleanup(plt.close,fig)
            fig.canvas.draw()
            np.testing.assert_array_equal(fig.axes[0].collections[0].get_offsets(),
                                           self.scope['realizations_by_class'][key][:,0,:]*[1.,-1.])
            self.assertEqual({line.get_label() for line in fig.axes[0].lines}, {'Expected front','RTS front'})
        self.assertTrue((self.scope['PARETO_RESULTS_DIR']/'pareto_fronts.json').is_file())

    def test_changed_controls_or_incomplete_batches_cannot_produce_stale_plots(self):
        self.prepare_fake_scenarios()
        self.scope['PREDICTION_SEED']=99
        with self.assertRaisesRegex(ValueError,'Controls changed'):
            self.run_cell('evaluate')
        self.scope['realizations_by_class'] = {}
        with self.assertRaisesRegex(ValueError,'Complete the realization batches'):
            self.run_cell('plots')

    def test_failed_realizations_do_not_interrupt_other_classes_or_plot_export(self):
        self.prepare_fake_scenarios()
        counts = {}
        def predict(scenario, mdp, xi, sequence, **kwargs):
            counts[mdp] = counts.get(mdp, 0) + 1
            if mdp == (3, 3) or (mdp == (5, 3) and counts[mdp] == 1):
                raise FloatingPointError('overflow encountered in exp')
            return sum(sequence), 1.
        self.scope['F_pred'] = predict
        with patch('tqdm.trange', side_effect=lambda n, **kwargs: range(n)):
            self.run_cell('evaluate')
        self.assertEqual(list(counts.values()), [200]*4)
        self.assertEqual(len(self.scope['realization_failures_by_class'][(3, 3)]), 200)
        self.assertEqual(len(self.scope['realization_failures_by_class'][(5, 3)]), 1)
        self.assertTrue(np.isnan(self.scope['measurements_by_class'][(3, 3)]).all())
        plt = self.scope['plt']
        self.addCleanup(plt.close, 'all')
        with patch.object(plt, 'show'):
            self.run_cell('plots')
        saved = json.loads((self.scope['PARETO_RESULTS_DIR']/'pareto_fronts.json').read_text())
        self.assertFalse(saved['classes']['(3, 3)']['available'])
        self.assertEqual(saved['classes']['(5, 3)']['excluded_sequence_indices'], [0])
        self.assertEqual(saved['classes']['38']['failed_realizations'], 0)


if __name__ == '__main__':
    unittest.main()
