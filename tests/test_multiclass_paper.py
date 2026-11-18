"""Small retained deployments and synthetic measurements; no full experiment runs."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiment_pipeline import Generate, Evaluate
from experiment_analysis.multiclass import load_parameters, threshold_design, MultiClassSRController, prepare_training
from experiment_analysis.multiclass_figures import multiclass_figure_data
from architectures import class_architectures
from network_evaluation import _cluster_partitions
from nodes import AP
from scenario_generation import build_scenario_from_nodes
from test_coexistence_tail import FakeSession

ROOT = Path(__file__).resolve().parents[1]


class Station:
    def __init__(self, identifier, xy):
        self.sta_id, self.xy = identifier, np.asarray(xy, float)
        self.arrival_time, self.sojourn_period = 0., 2.
        self.data_rates, self.max_tx_power = [10.], 20.
        self.connected_ap, self.closest_AP, self.association_history = None, None, []
        self.trajectory = {0.: self.xy.copy(), 2.: self.xy.copy()}
        self._mobility = SimpleNamespace(times=[0., 2.], trajectory=self.trajectory, next_jump=np.inf)
    def get_position(self, t): return self.xy.copy()
    def is_active(self, t): return self.arrival_time <= t < self.arrival_time + self.sojourn_period
    def update_closest_AP(self, ap): self.closest_AP = ap


def source_fixture():
    params, seed, _ = load_parameters(ROOT / 'Experiment 3/simulation_parameters.json')
    params.update(controller_capacity=(7, 3), simulation_time_horizon=2., sr_upload_frequency=2)
    params.pop('sr_ap_prop')
    frequencies = list(params['channel_freqs'].values())
    aps = [AP(i, np.array([i*10., 0.]), np.array([[0., 2.]]), frequencies[i//2],
              40, 20, -174, 0, 40) for i in range(8)]
    stas = [Station(i, [1., 1.]) for i in range(8)] + [Station(i, [61., 1.]) for i in range(8, 10)]
    scenario = build_scenario_from_nodes(stas, aps, params,
        partition_function=lambda active, t: [active[:3], active[3:6], active[6:]])
    scenario['experiment_seed'] = seed
    return scenario


def figure_fixture(training_duration=2000.):
    params, seed, controls = load_parameters(ROOT / 'Experiment 3/simulation_parameters.json')
    configs, radars = threshold_design(params, controls)
    part = {'channels': tuple(params['channel_freqs']), 'ap_prop': .5, 'selected_ap_ids': (0, 2, 4, 6),
            'eligible_ap_ids': tuple(range(8)), 'background_cca_dbm': -81.}
    results, measurements = {}, {}
    for i, (name, thresholds) in enumerate(configs.items()):
        r = {p: {'total_overhead_bytes': 10.+i, 'learning_performance': 1.} for p in thresholds['rapsova']}
        s = {ch: {'total_overhead_bytes': 5.+i, 'learning_performance': 2.} for ch in thresholds['sr']}
        totals = {framework: {field: sum(m[field] for m in mapping.values())
                    for field in ('total_overhead_bytes', 'learning_performance')}
                  for framework, mapping in (('rapsova', r), ('sr', s))}
        results[name] = {'thresholds': thresholds, 'seed': seed, 'simulation_parameters': params,
            'sr_participation': part, 'training_end_time': training_duration,
            'simulation_duration': training_duration,
            'rapsova_class_metrics': r, 'sr_class_metrics': s,
            'rapsova_metrics': totals['rapsova'], 'sr_metrics': totals['sr'],
            **{field: totals['rapsova'][field] + totals['sr'][field] for field in totals['rapsova']}}
        measurements[name] = {'evaluation_scope': ('final window of original deployment' if training_duration==2000.
                                                   else 'final window of simulated prefix'),
            'evaluation_start_time': training_duration-10., 'evaluation_end_time': training_duration,
            'evaluation_times': [training_duration-10.],
            'evaluation_required_rates_mbps': [[10.]], 'evaluation_active_sta_mask': [[True]],
            'evaluation_sta_ids': (0,), 'evaluation_ap_ids': (0,), 'evaluation_backend': 'ns3',
            'evaluation_fixed_cca_dbm': -62., 'sr_inference_ap_ids': part['eligible_ap_ids'],
            'sr_participation': part, 'initial_packet_state': 'empty queues; native association procedures',
            'window_mean_throughput_mbps': 10.+i, 'mean_jain_index': .8,
            'packet_delivery': {'mean_delivered_throughput_per_sta_mbps': 5.+i}}
    return multiclass_figure_data(results, measurements, configs, radars,
                                  source_scenario_path='fixture.pkl', evaluation_seed=1042)


class PaperTests(unittest.TestCase):
    def test_extend_capacity_without_resampling_physics_or_partitions(self):
        source = source_fixture()
        params = deepcopy(source['simulation_params'])
        params.update(controller_capacity=(8, 3), sr_ap_prop=.5)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'source.pkl'
            original = pickle.dumps(source)
            path.write_bytes(original)
            arguments = dict(seed=42, folder=Path(directory) / 'cache', protocol='multiclass_scenario')
            scenario, saved = Generate(params, path, **arguments)
            self.assertTrue(saved.is_file())
            self.assertEqual(path.read_bytes(), original)
            self.assertNotIn((8, 3), {c.MDP_class for c in source['subcontrollers_agents'].values()})
            self.assertIn((8, 3), {c.MDP_class for c in scenario['subcontrollers_agents'].values()})
            times = np.array([0., 1., 1.99])
            self.assertEqual(_cluster_partitions(source, times, 0), _cluster_partitions(scenario, times, 0))
            for a, b in zip(source['APs'], scenario['APs']):
                np.testing.assert_array_equal(a.position, b.position)
                np.testing.assert_array_equal(a.activation_durations, b.activation_durations)
                self.assertEqual(a.central_freq, b.central_freq)
            for a, b in zip(source['STAs'], scenario['STAs']):
                np.testing.assert_array_equal(a.get_position(1.), b.get_position(1.))
            self.assertEqual(len(scenario['sr_agents']), 4)
            self.assertTrue(all(len(row['selected_ap_ids']) == 1
                                for row in scenario['sr_participation']['by_channel'].values()))
            params['sr_ap_prop'] = 1.
            with patch('experiment_analysis.multiclass_scenario.build_scenario_from_nodes') as build:
                full, full_path = Generate(params, path, **arguments)
            build.assert_not_called()
            self.assertNotEqual(saved, full_path)
            self.assertEqual(len(full['sr_agents']), 8)
            params['alpha_4'] += 1
            with self.assertRaisesRegex(ValueError, 'Retain physical'):
                Generate(params, path, **arguments)

    def test_multichannel_training_clients_and_global_inference_on_every_ap(self):
        source = source_fixture()
        params = deepcopy(source['simulation_params'])
        params.update(controller_capacity=(8, 3), sr_ap_prop=.5)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'source.pkl'
            path.write_bytes(pickle.dumps(source))
            sampled, _ = Generate(params, path, seed=42, folder=Path(directory) / 'cache',
                                   protocol='multiclass_scenario')
        sr = MultiClassSRController(sampled, dict.fromkeys(params['channel_freqs'], 0.), seed=42,
            options={'history_length':3, 'agent_config':{'architecture':'DQA', 'hidden_sizes':(4,)}})
        self.assertEqual(set(sr.agents), set(sampled['sr_participation']['selected_ap_ids']))
        self.assertEqual(set(sr.global_models), set(params['channel_freqs']))
        sr.configure_thresholds(sampled['STAs'], sampled['APs'])
        for ap in sampled['APs']:
            if ap.ap_id not in sr.agents:
                self.assertEqual(ap.CCA_threshold, -81.)
        classes = {(n,m):0. for n in range(2,9) for m in (2,3)}
        result = {'qdb':SimpleNamespace(approximate_rewards=False), 'thresholds':{'rapsova':classes},
            'simulation_parameters':deepcopy(params), 'training_end_time':2., 'initial_cca_dbm':-82.,
            'rapsova_enabled':True, 'sr_enabled':True, 'sr_participation':sampled['sr_participation'],
            'sr_global_models':sr.snapshot(), 'sr_agent_config':sr.config, 'sr_cca_values':tuple(sr.actions.values)}
        evaluation = dict(params, radio_backend='ns3', fixed_cca_dbm=-62.)
        agent = SimpleNamespace(architecture='DQN', select_action=Mock(return_value=0))
        with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession), \
                patch('experiment_analysis.coexistence_evaluation._frozen_agent', return_value=agent) as frozen:
            measured = Evaluate(result, sampled, evaluation, duration=.04, progress=False, protocol='multiclass_tail')
        self.assertEqual(measured['evaluation_start_time'], 1.96)
        self.assertEqual(measured['initial_cca_dbm'], -62.)
        self.assertEqual(set(measured['sr_inference_ap_ids']), set(range(8)))
        first = measured['sr_inference_history'][0]['decisions']
        self.assertEqual({key[1] for _, key, _ in first}, set(range(8)))
        self.assertEqual({ch for ch, _, _ in first}, set(params['channel_freqs']))
        self.assertEqual({call.args[1] for call in frozen.call_args_list}, {(2,2), (8,3)})
        self.assertTrue(all(c.kwargs == {'exploration':False} for c in agent.select_action.call_args_list))
        sampled['simulation_params']['sr_ap_prop'] = 1.
        with self.assertRaisesRegex(ValueError, 'rerun the scenario'):
            prepare_training(sampled, sampled['simulation_params'], 42)

    def test_shared_figure_normalization_and_single_corrected_overhead(self):
        figures = figure_fixture()
        self.assertEqual(len(figures), 4)
        for data in figures.values():
            self.assertEqual(data['policy_keys'][0], 'config_01')
            self.assertEqual(data['raw_values'].shape, (2,5))
            self.assertEqual(data['metric_names'].count('Overhead (bytes)'), 1)
            self.assertEqual(data['raw_values'][0,1], 140. + 20./.5)
            self.assertEqual(data['overhead_adjustment']['all_observed_total_bytes'][0], 160.)
            self.assertEqual(data['raw_values'][0,2], 22.)
            np.testing.assert_array_equal(data['all_raw_values'], figures['figure_3_1']['all_raw_values'])
            np.testing.assert_allclose(data['normalized_values'][:,4], .8)


class NotebookCoverageTests(unittest.TestCase):
    def check_coverage(self, prop, *, sr_activity=True, end=500.):
        notebook = json.loads((ROOT / 'Experiment 3/Experiment_3.ipynb').read_text(encoding='utf-8'))
        cell = next(''.join(c['source']) for c in notebook['cells']
                    if c['cell_type'] == 'code' and 'observed_channels =' in ''.join(c['source']))
        preflight = cell[cell.index('observed = '):cell.index('training_results = {}')]
        params, _, _ = load_parameters(ROOT / 'Experiment 3/simulation_parameters.json', ap_prop=prop)
        agents = {i: {'mdp_class': ch} for i, ch in enumerate(params['channel_freqs'])} if prop else {}
        scenario = {'subcontrollers_agents': {
            i: SimpleNamespace(MDP_class=pair, first_decision_time=start)
            for i, (pair, start) in enumerate([((4,2),0.), ((5,3),0.), ((8,3),600.)])},
            'sr_agents': agents, 'sr_decision_times_dict': {0.: tuple(agents) if sr_activity else ()}}
        scope = dict(scenario=scenario, params=params, batch={'times': [0., end]},
                     AP_PROP=prop, class_architectures=class_architectures)
        output = StringIO()
        with redirect_stdout(output):
            exec(preflight, scope)
        return scope, output.getvalue()

    def test_zero_participation_and_missing_figure_class_do_not_stop_short_run(self):
        scope, output = self.check_coverage(0.)
        self.assertEqual(scope['missing'], {(8,3)})
        self.assertEqual(scope['observed_channels'], set())
        self.assertIn('threshold comparisons are inactive', output)
        self.assertIn('shared channel-38 model', output)
        self.assertEqual(scope['batch']['times'][-1], 500.)
        self.assertEqual(scope['AP_PROP'], 0.)

    def test_positive_participation_requires_sr_activity_but_allows_unvisited_class(self):
        scope, _ = self.check_coverage(.5)
        self.assertEqual(scope['missing'], {(8,3)})
        with self.assertRaisesRegex(ValueError, 'No SR training activity'):
            self.check_coverage(.5, sr_activity=False)
        scope, _ = self.check_coverage(.5, end=700.)
        self.assertEqual(scope['missing'], set())


if __name__ == '__main__':
    unittest.main()
