"""AP sampling, background CCA, inference scope and overhead correction."""
from copy import deepcopy
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiment_pipeline import Generate, Evaluate
from experiment_analysis.coexistence import metric_row, run_arm
from experiment_analysis.coexistence_scenario import validate_ap_prop
from experiment_analysis.coexistence_sr import CoexistenceSRController
from experiment_analysis.coexistence_figures import performance_figure_data
from experiment_analysis.multiclass_evaluation import FrozenChannels
from nodes import AP
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION
from test_coexistence_tail import small_scenario, FakeSession


def source_scenario():
    source = small_scenario()
    source['simulation_params']['fixed_cca_dbm'] = -81.
    source['APs'][1].central_freq = 5.19
    for i in range(2, 6):
        ap = AP(i, np.array([10. * i, 0.]), np.array([[0., .06]]),
                5.19 if i < 4 else 5.23, 40, 20, -174, 0, 40)
        ap.cluster_membership_history = {0: 0}
        source['APs'].append(ap)
    source['sr_schedule_version'] = SR_SCHEDULE_VERSION
    source['sr_decision_times_dict'] = {
        t: tuple(ap.ap_id for ap in source['APs'] if ap.is_active(t))
        for t in source['sr_decision_times_dict']}
    return source


def sampled_scenario(prop=.5):
    source = source_scenario()
    params = deepcopy(source['simulation_params'])
    params.update(sr_ap_prop=prop, sr_selected_channel=38)
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'source.pkl'
        path.write_bytes(pickle.dumps(source))
        return Generate(params, path, seed=42, target_class=(2, 2),
                        folder=Path(folder) / 'cache', protocol='sampled_sr_scenario')[0]


def controller(scenario):
    return CoexistenceSRController(scenario, 0., options={
        'history_length': 3, 'episode_length': 1,
        'agent_config': {'architecture': 'DQA', 'hidden_sizes': (4,),
                         'batch_size': 2, 'replay_capacity': 4}})


class SamplingTests(unittest.TestCase):
    def test_sampling_preserves_channels_and_source_and_is_reproducible(self):
        source = source_scenario()
        params = deepcopy(source['simulation_params'])
        params.update(sr_ap_prop=.5, sr_selected_channel=38)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'source.pkl'
            before = pickle.dumps(source)
            path.write_bytes(before)
            args = dict(seed=42, target_class=(2, 2), folder=Path(folder) / 'cache',
                        protocol='sampled_sr_scenario')
            sampled, cache = Generate(params, path, **args)
            again, same_cache = Generate(params, path, **args)
            self.assertEqual(cache, same_cache)
            self.assertEqual(sampled['sr_participation'], again['sr_participation'])
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([a.central_freq for a in source['APs']],
                             [a.central_freq for a in sampled['APs']])
            self.assertEqual(source['decision_times_dict'], sampled['decision_times_dict'])
            self.assertEqual(len(sampled['sr_agents']), 2)
            self.assertEqual(sampled['sr_participation']['eligible_ap_ids'], (0, 1, 2, 3))
            self.assertTrue(all(set(ids) <= sampled['sr_agents'].keys()
                                for ids in sampled['sr_decision_times_dict'].values()))
            params['sr_ap_prop'] = 1.
            full, other_cache = Generate(params, path, **args)
            self.assertNotEqual(cache, other_cache)
            self.assertEqual(set(full['sr_agents']), {0, 1, 2, 3})
            self.assertTrue(set(sampled['sr_agents']) <= set(full['sr_agents']))
            params['sr_ap_prop'] = .1
            tiny, _ = Generate(params, path, **args)
            self.assertEqual(len(tiny['sr_agents']), 1)
            params['channel_freqs'] = {38: 5.19}
            with self.assertRaisesRegex(ValueError, 'including channels'):
                Generate(params, path, **args)

    def test_invalid_proportions_and_changed_selection_fail_before_training(self):
        for value in (-.5, 1.01, True, np.nan, np.inf, '0.5'):
            with self.assertRaisesRegex(ValueError, 'AP_PROP'):
                validate_ap_prop(value)
        scenario = sampled_scenario()
        scenario['simulation_params']['sr_ap_prop'] = 1.
        with patch('experiment_analysis.coexistence.training_signature') as fingerprint:
            with self.assertRaisesRegex(ValueError, 'rerun the scenario'):
                run_arm(scenario, (2, 2), 0., 0., folder='not-written')
        fingerprint.assert_not_called()

    def test_only_sampled_clients_train_and_upload_with_background_minus_81(self):
        scenario = sampled_scenario()
        scenario['simulation_params']['radio_backend'] = 'python'
        sr = controller(scenario)
        chosen = set(scenario['sr_participation']['selected_ap_ids'])
        self.assertEqual(set(sr.agents), chosen)
        self.assertEqual(set(sr.global_models), {38})
        sr.end_time = .02
        stas = [SimpleNamespace(sta_id=99, connected_ap=scenario['APs'][0], is_active=lambda t: True)]
        aps = scenario['APs']
        radio_keys = [('ap', a.ap_id) for a in aps] + [('sta', 99)]
        sr.environment = SimpleNamespace(observation=lambda key: np.zeros(3, np.float32),
            step=Mock(side_effect=lambda t, *a, **kw: {'time': t,
                'device_rates_mbps': dict.fromkeys(radio_keys, 1.), 'link_interference_mw': {}}))
        for local in sr.agents.values():
            local.observe = Mock(side_effect=lambda *args, agent=local: setattr(agent, 'update_count', agent.update_count + 1))
        sr.after_event(0., stas, aps)
        for ap in aps:
            if ap.ap_id not in chosen:
                self.assertEqual(ap.CCA_threshold, -81.)
                self.assertEqual(sr.thresholds[('ap', ap.ap_id)], -81.)
        sr.before_event(.01, stas, aps)
        sr.after_event(.01, stas, aps)
        sr.before_event(.02, stas, aps)
        for local in sr.agents.values():
            self.assertEqual(local.observe.call_count, 2)
        self.assertEqual({r['ap_id'] for r in sr.reward_history}, chosen)
        self.assertEqual(set(sr.federation_events[-1]['accepted']), chosen)
        # A STA moving out of a participating BSS loses its learned threshold.
        stas[0].connected_ap = next(ap for ap in aps if ap.ap_id not in chosen)
        sr.thresholds[('sta', 99)] = -42.
        sr.configure_thresholds(stas, aps)
        self.assertEqual(stas[0].CCA_threshold, -81.)

    def test_frozen_policy_covers_untrained_channel_aps_and_resets_other_channels(self):
        scenario = sampled_scenario()
        sr = controller(scenario)
        params = deepcopy(scenario['simulation_params'])
        params['fixed_cca_dbm'] = -62.
        result = {'sr_global_models': sr.snapshot(), 'sr_agent_config': sr.config,
                  'sr_cca_values': tuple(sr.actions.values), 'initial_cca_dbm': -82.,
                  'sr_participation': scenario['sr_participation']}
        frozen = FrozenChannels(result, params)
        before = deepcopy(result['sr_global_models'])
        aps = scenario['APs']
        stas = [SimpleNamespace(sta_id=99, connected_ap=aps[0])]
        session = SimpleNamespace(ap_ids=[a.ap_id for a in aps], sta_ids=[99], set_cca=Mock(),
                                  snapshot={'device_interference_dbm': [-70.] * 7})
        frozen.step(0., stas, aps, None, session)
        self.assertEqual({key[1] for _, key, _ in frozen.history[0]['decisions']}, {0, 1, 2, 3})
        self.assertEqual(session.set_cca.call_args.args[0][('ap', 4)], -62.)
        frozen.thresholds[('sta', 99)] = -42.
        stas[0].connected_ap = aps[4]
        frozen.step(.01, stas, aps, None, session)
        self.assertEqual(session.set_cca.call_args.args[0][('sta', 99)], -62.)
        self.assertEqual(frozen.policies[38].agent.update_count, 0)
        for name, weights in before[38].items():
            self.assertTrue(torch.equal(weights, result['sr_global_models'][38][name]))

    def test_tail_evaluation_uses_minus_62_baseline_and_full_channel_policy(self):
        scenario = sampled_scenario()
        sr = controller(scenario)
        params = deepcopy(scenario['simulation_params'])
        params.update(radio_backend='ns3', fixed_cca_dbm=-62.)
        result = {'training_end_time': .06, 'qdb': SimpleNamespace(approximate_rewards=False),
                  'simulation_parameters': scenario['simulation_params'], 'target_class': (2, 2),
                  'thresholds': (None, 0.), 'rapsova_enabled': False, 'sr_enabled': True,
                  'initial_cca_dbm': -82., 'sr_participation': scenario['sr_participation'],
                  'sr_global_models': sr.snapshot(), 'sr_agent_config': sr.config,
                  'sr_cca_values': tuple(sr.actions.values)}
        with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession):
            measured = Evaluate(result, scenario, params, duration=.04, progress=False, protocol='coexistence_tail')
            self.assertEqual(measured['sr_inference_ap_ids'], (0, 1, 2, 3))
            first = measured['sr_inference_history'][0]['decisions']
            self.assertEqual({key[1] for _, key, _ in first}, {0, 1, 2, 3})
            result.update(sr_enabled=False, initial_cca_dbm=-81., thresholds=(0., None))
            baseline = Evaluate(result, scenario, params, duration=.04, progress=False, protocol='coexistence_tail')
        self.assertEqual(baseline['initial_cca_dbm'], -62.)
        self.assertEqual(baseline['sr_inference_history'], [])
        self.assertEqual(FakeSession.instances[-1].scenario['simulation_params']['ns3']['cca_sensitivity_dbm'], -62.)
        self.assertEqual(scenario['simulation_params']['fixed_cca_dbm'], -81.)

    def test_figures_correct_only_sr_overhead_and_keep_observed_bytes(self):
        pairs = [(0., 0.), (225., 0.), (0., 10.), (225., 10.)]
        keys = pairs + [(0., None), (225., None), (None, 0.), (None, 10.)]
        participation = sampled_scenario()['sr_participation']
        results, measured = {}, {}
        for key in keys:
            r, s = 100. if key[0] is not None else 0., 40. if key[1] is not None else 0.
            results[key] = {'thresholds': key, 'target_class': (5, 3), 'seed': 42,
                'training_end_time': 2000., 'simulation_parameters': {},
                'sr_participation': participation, 'total_overhead_bytes': r + s, 'learning_performance': 3.,
                'rapsova_metrics': {'total_overhead_bytes': r, 'learning_performance': 1.},
                'sr_metrics': {'total_overhead_bytes': s, 'learning_performance': 2.}}
            measured[key] = {'evaluation_start_time': 1990., 'evaluation_end_time': 2000.,
                'evaluation_times': [1990.], 'evaluation_required_rates_mbps': [[10.]],
                'evaluation_active_sta_mask': [[True]], 'evaluation_sta_ids': (0,), 'evaluation_ap_ids': (0,),
                'evaluation_scope': 'final window of original deployment', 'evaluation_backend': 'ns3',
                'evaluation_fixed_cca_dbm': -62., 'sr_participation': participation,
                'initial_packet_state': 'empty queues; native association procedures',
                'window_mean_throughput_mbps': 10., 'mean_jain_index': .7,
                'packet_delivery': {'mean_delivered_throughput_per_sta_mbps': 4.}}
        figures = performance_figure_data(results, measured, pairs, source_scenario_path='fixture.pkl', evaluation_seed=1042)
        data = figures['figure_2_1']
        np.testing.assert_allclose(data['raw_values'][:, 1], [180., 100., 80.])
        self.assertEqual(data['overhead_adjustment']['all_observed_total_bytes'][0], 140.)
        self.assertEqual(results[(0., 0.)]['total_overhead_bytes'], 140.)
        self.assertEqual(metric_row(results[(0., 0.)], measured[(0., 0.)])['Learning performance'], 3.)
        results[(0., 0.)]['sr_participation'] = dict(participation, ap_prop=1.)
        self.assertEqual(metric_row(results[(0., 0.)], measured[(0., 0.)])['Overhead (bytes)'], 140.)


if __name__ == '__main__':
    unittest.main()
