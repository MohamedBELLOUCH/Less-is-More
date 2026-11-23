"""Paper sequences: tiny real runs, cache provenance and notebook wiring."""
from pathlib import Path
import json
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from DQN_architecture import DQN_Subcontroller
from experiment_analysis import sequence_experiment as seq
from experiment_analysis.multiclass_scenario import sample_sr_clients
from experiment_analysis.multiclass import MultiClassSRController
from experiment_pipeline import Simulate
from nodes import AP
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from test_multiclass import Station, FakeSession
from ns3_backend.experiment import simulate_mdp_classes

ROOT = Path(__file__).resolve().parents[1]


def tiny_scenario():
    params, _, _ = seq.load_parameters(ROOT / 'Experiment 4/simulation_parameters.json')
    params.update(controller_capacity=(2, 2), simulation_time_horizon=.06, sr_upload_frequency=2)
    aps = [AP(i, [i*3., 0.], [[0., .06]], frequency, 40, 20, -174, 0, 40)
           for i, frequency in enumerate(f for f in params['channel_freqs'].values() for _ in range(2))]
    for ap in aps:
        ap.cluster_membership_history = {0: ap.ap_id//2}
    controllers = {}
    times = {round(i*.01, 2): [] for i in range(7)}
    for identifier, start, stas, pairs in [((0,0,0), 0., [0,1], [0,1]),
                                          ((0,1,0), 0., [2,3], [2,3]),
                                          ((0,0,1), .03, [0,1], [0,1])]:
        end = round(start+.02, 2)
        controllers[identifier] = DQN_Subcontroller(identifier, start, end, stas, pairs, 3, episode_length=1)
        for t in times:
            if start <= t <= end:
                times[t].append(identifier)
    scenario = {'simulation_params': params, 'experiment_seed': 42, 'generated_duration': .06,
        'APs': aps, 'STAs': [Station(i) for i in range(4)],
        'subcontrollers_agents': controllers, 'decision_times_dict': times,
        'Free_STAs': {}, 'Clusters': {0: {0: {0: [[0,1],[0,1]], 1: [[0,1],[0,1]]},
                                         1: {0: [[2,3],[2,3]]}}}, 'sr_schedule_version': SR_SCHEDULE_VERSION,
        'sr_aggregation_round_times': [.02, .04, .06],
        'sr_decision_times_dict': {t: tuple(range(8)) for t in times if t < .06},
        'sr_agents': {ap.ap_id: {'mdp_class': ch} for ch in params['channel_freqs']
                      for ap in aps if ap.central_freq == params['channel_freqs'][ch]}}
    return sample_sr_clients(scenario, .5, 42, -81.)


def synthetic_figures():
    scenario = tiny_scenario()
    scenario['simulation_params']['controller_capacity'] = (8, 3)
    design = seq.build_sequence_design(scenario, n_points=200)
    results = []
    for index in range(200):
        sequences = seq.decode_sequence(design, index)
        metrics = {f: {k: {'total_overhead_bytes': 10.+index, 'learning_performance': 2.+index}
                       for k in mapping} for f, mapping in sequences.items()}
        results.append({'threshold_sequences': sequences, 'design_digest': design['digest'],
            'seed': 42, 'simulation_parameters': scenario['simulation_params'],
            'sr_participation': scenario['sr_participation'], 'training_end_time': .06,
            'rapsova_class_metrics': metrics['rapsova'], 'sr_class_metrics': metrics['sr'],
            'training_cache_path': f'fixture_{index}.pt'})
    return seq.sequence_figure_data(results, design, source_scenario_path='source.pkl', scenario_path='sample.pkl'), results, design


class SequenceExperimentTests(unittest.TestCase):
    def test_defaults_and_joint_sobol_lengths_include_zero_and_empty_rounds(self):
        params, seed, controls = seq.load_parameters(ROOT/'Experiment 4/simulation_parameters.json')
        self.assertEqual((seed, params['sr_ap_prop'], controls['n_sobol_points']), (42, .5, 200))
        self.assertEqual((params['zeta_small'], params['beta'], params['sr_upload_frequency']), (32, 10, 10000))
        self.assertEqual(params['fixed_cca_dbm'], -81.)
        scenario = tiny_scenario()
        scenario['simulation_params']['controller_capacity'] = (8, 3)
        scenario['sr_decision_times_dict'][.03] = ()
        design = seq.build_sequence_design(scenario)
        self.assertEqual(len(design['classes']), 18)
        self.assertEqual(design['event_counts'][2,2], 2)
        self.assertEqual(design['event_counts'][38], 3)
        self.assertEqual(design['event_counts'][8,3], 0)
        self.assertEqual(design['lengths'][8,3], 1)
        self.assertEqual(design['normalized'].shape, (200, 27))
        self.assertEqual(design['generated_points'], 256)
        np.testing.assert_array_equal(design['normalized'], seq.build_sequence_design(scenario)['normalized'])
        self.assertFalse(np.array_equal(design['normalized'], seq.build_sequence_design(scenario, seed=2027)['normalized']))
        decoded = seq.decode_sequence(design, 0)
        for pair, maximum in [((4,2), 480.), ((5,3), 900.), ((8,3), 1440.)]:
            start, end = design['slices'][pair]
            np.testing.assert_array_equal(decoded['rapsova'][pair], design['normalized'][0,start:end]*maximum)
        self.assertNotEqual(decoded['sr'][38], decoded['sr'][46])

    def test_real_tiny_joint_training_audits_sequences_and_resumes_exact_cache(self):
        scenario = tiny_scenario()
        original = pickle.dumps(scenario)
        design = seq.build_sequence_design(scenario, n_points=2)
        batch = seq.prepare_sequence_training(scenario, scenario['simulation_params'], 42, design)
        options = {'history_length': 3, 'episode_length': 1, 'record_reward_history': False,
                   'agent_config': {'architecture': 'DQA', 'hidden_sizes': (4,), 'batch_size': 2, 'replay_capacity': 4}}
        values = seq.decode_sequence(design, 0)
        with TemporaryDirectory() as folder:
            result = Simulate(batch, values, folder=folder, sr_options=options, progress=False, protocol='multiclass_sequences')
            self.assertFalse(result['training_cache_hit'])
            self.assertNotIn('qdb', result)
            self.assertNotIn('sr_reward_history', result)
            for key, count in design['event_counts'].items():
                expected = values['rapsova' if isinstance(key, tuple) else 'sr'][key][:count]
                self.assertEqual(tuple(value for _, value in result['applied_thresholds'][key]), expected)
            with patch.object(seq, '_train', side_effect=AssertionError('Must reuse completed training')):
                cached = Simulate(batch, values, folder=folder, sr_options=options, progress=False, protocol='multiclass_sequences')
            self.assertTrue(cached['training_cache_hit'])
            self.assertEqual(cached['training_cache_path'], result['training_cache_path'])
            with patch.object(seq, '_train', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    seq.run_sequence_configuration(batch, seq.decode_sequence(design, 1), folder=folder, sr_options=options, progress=False)
            self.assertEqual(len(list(Path(folder).glob('*.pt'))), 1)
        self.assertEqual(pickle.dumps(scenario), original)

    def test_native_sequence_consumption_shared_by_simultaneous_controllers(self):
        scenario = tiny_scenario()
        scenario['simulation_params']['radio_backend'] = 'ns3'
        with patch('ns3_backend.experiment.Session', FakeSession), patch('ns3_backend.experiment.check_runtime'):
            result = simulate_mdp_classes(scenario, {(2,2):60.}, progress=False, threshold_sequences={(2,2):[0.,60.]})
        self.assertEqual(sorted(row['upload_threshold'] for row in result['history']), [0.,0.,60.])
        self.assertEqual([row['upload_threshold'] for row in result['history'] if row['scheduled_upload_time']==.05], [60.])

    def test_sr_history_suppression_keeps_round_metrics_and_schedule(self):
        scenario = tiny_scenario()
        sr = MultiClassSRController(scenario, dict.fromkeys(scenario['simulation_params']['channel_freqs'], 10.),
            seed=42, options={'record_reward_history': False, 'history_length': 3},
            sequences={ch: [0., 10., 5.] for ch in scenario['simulation_params']['channel_freqs']})
        sr.reward_history.append({'unused': True})
        self.assertEqual(len(sr.reward_history), 0)
        for index in range(3):
            sr._federate((index+1)*2, set())
        self.assertEqual([row['threshold'] for row in sr.federation_events if row['channel']==38], [0.,10.,5.])
        self.assertEqual(sr.metrics_by_class(.06)[38]['triggering_events'], 3)

    def test_figures_have_positive_performance_and_only_sr_scaled(self):
        figures, results, design = synthetic_figures()
        for data in figures.values():
            self.assertEqual(data['raw_values'].shape, (200,2))
            scale = 2. if data['framework']=='sr' else 1.
            np.testing.assert_array_equal(data['raw_values'][:,0], (np.arange(200)+10)*scale)
            np.testing.assert_array_equal(data['raw_values'][:,1], np.arange(200)+2)
            np.testing.assert_array_equal(data['observed_overhead_bytes'], np.arange(200)+10)
        with self.assertRaisesRegex(ValueError, 'full Sobol'):
            seq.sequence_figure_data(results[:-1], design, source_scenario_path='', scenario_path='')
        results[1]['seed'] = 43
        with self.assertRaisesRegex(ValueError, 'same full scenario'):
            seq.sequence_figure_data(results, design, source_scenario_path='', scenario_path='')

    def test_notebook_four_local_styles_legends_crop_and_empty_outputs(self):
        notebook = json.loads((ROOT/'Experiment 4/objective_spaces.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        self.assertIn('AP_PROP = 0.5', next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'))
        self.assertIn("protocol='multiclass_sequences'", cells['exp4-training'])
        self.assertIn("protocol='multiclass_scenario'", cells['exp4-scenario'])
        figures, _, _ = synthetic_figures()
        with TemporaryDirectory() as folder:
            for index in range(1,5):
                scope = {f'figure_4_{index}': figures[f'figure_4_{index}'], 'EXPERIMENT_DIR': Path(folder)}
                with patch.object(Figure, 'savefig') as save, patch('matplotlib.pyplot.show'):
                    exec(cells[f'exp4-figure-{index}-plot'], scope)
                    scope['fig'].canvas.draw()
                self.assertEqual(save.call_args.args[0], Path(folder)/f'figure_4_{index}.pdf')
                self.assertEqual(save.call_args.kwargs['bbox_inches'], 'tight')
                self.assertEqual(save.call_args.kwargs['pad_inches'], 0)
                self.assertEqual(tuple(scope['fig'].get_size_inches()), (5.2,5.2))
                self.assertEqual(len(scope['ax'].collections), 1)
                self.assertEqual([t.get_text() for t in scope['ax'].get_legend().texts], ['Threshold sequences'])
                plt.close(scope['fig'])

    def test_notebook_duration_controls_design_training_figures_and_cache(self):
        import pandas as pd
        from copy import deepcopy
        from tqdm.auto import tqdm
        from experiment_analysis.coexistence_scenario import generation_signature
        from scenario_duration import simulation_prefix, scenario_duration, resolve_simulation_duration
        notebook = json.loads((ROOT/'Experiment 4/objective_spaces.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
        controls_scope = {}
        exec(cells['exp4-controls'], controls_scope)
        self.assertEqual(controls_scope['SIMULATION_DURATION'], 500.)
        scenario = tiny_scenario()
        params = scenario['simulation_params']
        params['controller_capacity'] = (8, 3)
        scenario['experiment_generation_signature'] = generation_signature(params, 42)
        _, _, controls = seq.load_parameters(ROOT/'Experiment 4/simulation_parameters.json')
        controls.update(n_sobol_points=1, sr_options={'history_length':3, 'episode_length':1,
            'agent_config':{'architecture':'DQA', 'hidden_sizes':(4,), 'batch_size':2, 'replay_capacity':4}})
        scope = dict(deepcopy=deepcopy, pd=pd, pickle=pickle, scenario=scenario,
            SIMULATION_DURATION=.03, AP_PROP=.5, TRAINING_BACKEND='python', PARAMETERS_PATH='unused',
            load_parameters=lambda *a, **kw: (params,42,controls), generation_signature=generation_signature,
            simulation_prefix=simulation_prefix, scenario_duration=scenario_duration,
            resolve_simulation_duration=resolve_simulation_duration, display=lambda *args:None,
            build_sequence_design=seq.build_sequence_design, decode_sequence=seq.decode_sequence,
            prepare_sequence_training=seq.prepare_sequence_training, sequence_figure_data=seq.sequence_figure_data,
            Simulate=Simulate, sr_overhead_scale=lambda p: 1/p if p else 0.,
            tqdm=lambda *a, **kw: tqdm(*a, **kw, disable=True))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            scope.update(EXPERIMENT_DIR=root, CACHE_DIR=root/'cache',
                         SOURCE_SCENARIO_PATH=root/'source.pkl', SCENARIO_PATH=root/'scenario.pkl')
            exec(cells['exp4-design'], scope)
            self.assertEqual(scope['design']['event_counts'][38], 1)
            self.assertEqual(scope['design']['event_counts'][8,3], 0)
            exec(cells['exp4-training'], scope)
            first = scope['training_results'][0]
            self.assertEqual(first['training_end_time'], .03)
            self.assertEqual(len(scope['batch']['times']), 4)
            exec(cells['exp4-data'], scope)
            for data in scope['figure_data'].values():
                self.assertEqual(data['simulation_duration'], .03)
                self.assertEqual(data['scenario_duration'], .06)
            scope['SIMULATION_DURATION'] = None
            for name in ('exp4-training', 'exp4-data'):
                with self.assertRaisesRegex(ValueError, 'SIMULATION_DURATION changed'):
                    exec(cells[name], scope)
            exec(cells['exp4-design'], scope)
            self.assertEqual(scope['design']['event_counts'][38], 3)
            exec(cells['exp4-training'], scope)
            full = scope['training_results'][0]
            self.assertEqual(full['training_end_time'], .06)
            self.assertNotEqual(first['training_cache_path'], full['training_cache_path'])
            self.assertEqual(scenario_duration(scenario), .06)
            # Zero SR participation also permits a prefix with no SR events.
            from experiment_analysis.multiclass_scenario import sample_sr_clients
            params['sr_ap_prop'] = 0.
            scope.update(AP_PROP=0., SIMULATION_DURATION=.03,
                         scenario=sample_sr_clients(scenario,0.,42,-81.))
            exec(cells['exp4-design'], scope)
            self.assertEqual(scope['design']['event_counts'][38], 0)


if __name__ == '__main__':
    unittest.main()
