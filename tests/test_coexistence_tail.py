"""Small deterministic final-window tests; no training or native worker is started."""
from bisect import bisect_right
from copy import deepcopy
import hashlib
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiment_pipeline import Generate, Evaluate
from experiment_analysis.coexistence_evaluation import scenario_tail
from experiment_analysis.coexistence_scenario import reuse_single_channel_scenario
from experiment_analysis.coexistence_sr import CoexistenceSRController
from network_evaluation import _cluster_partitions
from ns3_backend.client import validate_config
from ns3_backend.scenario import prepare_scenario, demands_at, manifest_lines
from nodes import AP
from test_coexistence import fixture as controller_fixture


class Mobility:
    def __init__(self, birth, identifier):
        self.times = [birth, birth + .01, birth + .02, birth + .03]
        self.trajectory = {t: np.array([identifier + i, 1.]) for i, t in enumerate(self.times)}
        self.next_jump = 1.

    def position_at(self, t):
        return self.trajectory[self.times[bisect_right(self.times, t) - 1]]


class Station:
    def __init__(self, identifier, birth, death):
        self.sta_id, self.arrival_time, self.sojourn_period = identifier, birth, death - birth
        self.data_rates, self.max_tx_power = [10., 20.], 20.
        self._mobility = Mobility(birth, identifier)
        self.trajectory = self._mobility.trajectory

    def is_active(self, t):
        return self.arrival_time <= t < self.arrival_time + self.sojourn_period

    def get_position(self, t):
        return self._mobility.position_at(t)


def small_scenario():
    params = deepcopy(controller_fixture()['simulation_params'])
    params.update(simulation_time_horizon=.06, radio_backend='ns3', fixed_cca_dbm=-62.)
    params['sr_upload_frequency'] = 2
    ap0 = AP(0, np.array([0., 0.]), np.array([[0., .06]]), 5.19, 40, 20, -174, 0, 40)
    ap1 = AP(1, np.array([10., 0.]), np.array([[0., .03], [.04, .06]]), 5.23, 40, 20, -174, 0, 40)
    ap0.cluster_membership_history = {0: 0, 4: 1, 5: 0}
    ap1.cluster_membership_history = {0: 0, 5: 0}
    params['channel_freqs'] = {38: 5.19, 46: 5.23}
    key = (0, 0, 0)
    times = [0., .01, .02, .025, .03, .04, .05, .06]
    source = {
        'simulation_params': params, 'experiment_seed': 42, 'generated_duration': .06,
        'stopping_time': .06, 'stopping_reason': 'duration_reached',
        'APs': [ap0, ap1], 'STAs': [Station(0, 0., .06), Station(1, 0., .025), Station(2, .03, .06)],
        'decision_times_dict': {t: [key] if t < .025 else [] for t in times},
        'subcontrollers_agents': {key: SimpleNamespace(MDP_class=(2, 2),
            controlled_stas=[0, 1], controlled_aps=[0, 1], first_decision_time=0.,
            upload_instant=.02, membership_end_time=.025)},
        'sr_decision_times_dict': {t: tuple(ap.ap_id for ap in (ap0, ap1) if ap.is_active(t))
                                   for t in np.arange(0., .06, .01)},
        'sr_aggregation_round_times': [.02, .04, .06],
    }
    return prepare_scenario(source, 42)


class FakeSession:
    instances = []

    def __init__(self, scenario, seed):
        self.scenario, self.time = scenario, 0.
        self.ap_ids = [a.ap_id for a in scenario['APs']]
        self.sta_ids = [s.sta_id for s in scenario['STAs']]
        self.ap_index = {key: i for i, key in enumerate(self.ap_ids)}
        self.sta_index = {key: i for i, key in enumerate(self.sta_ids)}
        self.runtime = {'backend': 'test stub'}
        self.snapshot = {'delivered_bytes': np.zeros(len(self.sta_ids)),
                         'actual_ap_ids': [-1] * len(self.sta_ids),
                         'device_interference_dbm': [-70.] * (len(self.ap_ids) + len(self.sta_ids)),
                         'links': [{'rx_dbm': -40. - a, 'sinr_db': 20.}
                                   for a in self.ap_ids for _ in self.sta_ids]}
        self.assigned, self.cca = [], []
        self.instances.append(self)

    def advance(self, t):
        for sta in self.scenario['STAs']:
            active_time = max(0., min(t, sta.arrival_time + sta.sojourn_period)
                              - max(self.time, sta.arrival_time))
            self.snapshot['delivered_bytes'][self.sta_index[sta.sta_id]] += active_time * 1e6 / 8
            if not sta.is_active(t):
                self.snapshot['actual_ap_ids'][self.sta_index[sta.sta_id]] = -1
        self.time = t

    def associate(self, values):
        self.assigned.append(dict(values))
        for sta, ap in values.items():
            self.snapshot['actual_ap_ids'][self.sta_index[sta]] = -1 if ap is None else ap

    def set_cca(self, values):
        self.cca.append(dict(values))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class TailTests(unittest.TestCase):
    def test_single_channel_copy_preserves_source_and_reuses_exact_cache(self):
        source = small_scenario()
        params = deepcopy(source['simulation_params'])
        params['channel_freqs'] = {38: 5.19}
        with TemporaryDirectory() as temporary:
            source_path = Path(temporary) / 'source.pkl'
            source_path.write_bytes(pickle.dumps(source))
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            derived, path = Generate(params, source_path, seed=42, target_class=(2, 2),
                                      folder=Path(temporary) / 'derived', protocol='single_channel_scenario')
            again, again_path = reuse_single_channel_scenario(params, source_path, seed=42,
                                      target_class=(2, 2), folder=path.parent)
            self.assertEqual(path, again_path)
            self.assertEqual(hashlib.sha256(source_path.read_bytes()).hexdigest(), digest)
            self.assertTrue(all(a.central_freq == 5.19 for a in derived['APs']))
            self.assertEqual(derived['decision_times_dict'], source['decision_times_dict'])
            self.assertEqual(derived['sr_mdp_observation_counts'], {38: 3})
            self.assertEqual(again['sr_agents'][1]['mdp_class'], 38)
            np.testing.assert_array_equal(derived['STAs'][0].get_position(.04), source['STAs'][0].get_position(.04))
            params['alpha_4'] += 1
            with self.assertRaisesRegex(ValueError, 'physical settings'):
                reuse_single_channel_scenario(params, source_path, seed=42, target_class=(2, 2), folder=path.parent)

    def test_tail_retains_activity_positions_partitions_and_original_demands(self):
        source = small_scenario()
        before = pickle.dumps(source)
        window = scenario_tail(source, source['simulation_params'], duration=.04)
        self.assertAlmostEqual(window['source_start_time'], .02)
        absolute = np.array([.02, .03, .04, .05])
        local = np.array([0., .01, .02, .03])
        self.assertEqual(_cluster_partitions(source, absolute, 0), _cluster_partitions(window, local, 0))
        for t, original_t in zip(local, absolute):
            for sta in window['STAs']:
                original = next(s for s in source['STAs'] if s.sta_id == sta.sta_id)
                self.assertEqual(sta.is_active(t), original.is_active(original_t))
                if sta.is_active(t):
                    np.testing.assert_allclose(sta.get_position(t), original.get_position(original_t))
            np.testing.assert_array_equal(demands_at(window, [0, 1, 2], t), demands_at(source, [0, 1, 2], original_t))
        self.assertIn((0, 0, 0), window['decision_times_dict'][0.])
        self.assertEqual(before, pickle.dumps(source))
        self.assertTrue(any('MOVE 0' in line for line in manifest_lines(window, 1042)))
        for duration in (0., .07, .035):
            with self.assertRaises(ValueError):
                scenario_tail(source, source['simulation_params'], duration=duration)

    def test_frozen_tail_uses_committed_agents_and_minus_62_baseline(self):
        source = small_scenario()
        params = deepcopy(source['simulation_params'])
        result = {'training_end_time': .06, 'qdb': SimpleNamespace(approximate_rewards=False),
                  'simulation_parameters': params, 'target_class': (2, 2), 'thresholds': (0., None),
                  'rapsova_enabled': True, 'sr_enabled': False, 'initial_cca_dbm': -62.}
        original = pickle.dumps(source)
        agent = SimpleNamespace(architecture='DQA', select_action=Mock(return_value=0))
        with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession), \
                patch('experiment_analysis.coexistence_evaluation._frozen_agent', return_value=agent) as load, \
                patch('experiment_analysis.coexistence_evaluation.FrozenChannels') as sr:
            measured = Evaluate(result, source, params, duration=.04, progress=False, protocol='coexistence_tail')
        self.assertEqual(load.call_count, 1)
        self.assertIs(load.call_args.args[2], result['qdb'])
        sr.assert_not_called()
        self.assertTrue(all(call.kwargs == {'exploration': False} for call in agent.select_action.call_args_list))
        self.assertEqual(FakeSession.instances[-1].scenario['simulation_params']['ns3']['cca_sensitivity_dbm'], -62.)
        self.assertEqual(original, pickle.dumps(source))
        np.testing.assert_array_equal(measured['evaluation_active_sta_mask'],
                                      [[1, 1, 0], [1, 0, 1], [1, 0, 1], [1, 0, 1]])
        self.assertAlmostEqual(measured['packet_delivery']['total_delivered_bits'], 75000.)
        self.assertAlmostEqual(measured['packet_delivery']['mean_delivered_throughput_per_sta_mbps'], .9375)
        self.assertEqual(measured['evaluation_end_time'], .06)
        self.assertEqual(measured['initial_cca_dbm'], -62.)
        self.assertTrue(np.isfinite(measured['window_mean_throughput_mbps']))
        self.assertGreater(measured['mean_jain_index'], 0.)
        params['ns3']['cca_sensitivity_dbm'] = -62.
        validate_config(params)
        params['ns3']['cca_sensitivity_dbm'] = 62.
        with self.assertRaises(ValueError):
            validate_config(params)

    def test_sr_tail_uses_frozen_weights_and_retains_sr_initial_cca(self):
        source = small_scenario()
        params = deepcopy(source['simulation_params'])
        params['channel_freqs'] = {38: 5.19}
        source['simulation_params'] = params
        for ap in source['APs']:
            ap.central_freq = 5.19
        controller = CoexistenceSRController(controller_fixture(), 0., options={
            'history_length': 3, 'agent_config': {'architecture': 'DQA', 'hidden_sizes': (4,),
                                                  'batch_size': 2, 'replay_capacity': 4}})
        models = controller.snapshot()
        before = deepcopy(models)
        result = {'training_end_time': .06, 'qdb': SimpleNamespace(approximate_rewards=False),
                  'simulation_parameters': params, 'target_class': (2, 2), 'thresholds': (None, 0.),
                  'rapsova_enabled': False, 'sr_enabled': True, 'initial_cca_dbm': -82.,
                  'sr_global_models': models, 'sr_agent_config': controller.config,
                  'sr_cca_values': tuple(controller.actions.values)}
        with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession), \
                patch('experiment_analysis.coexistence_evaluation._frozen_agent') as rapsova:
            measured = Evaluate(result, source, params, duration=.04, progress=False,
                                protocol='coexistence_tail')
        rapsova.assert_not_called()
        self.assertEqual(measured['initial_cca_dbm'], -82.)
        self.assertEqual(len(measured['sr_inference_history']), 4)
        self.assertEqual([len(row['decisions']) for row in measured['sr_inference_history']], [2, 1, 2, 2])
        self.assertEqual(len(FakeSession.instances[-1].cca), 4)
        for thresholds in FakeSession.instances[-1].cca:
            self.assertTrue(set(thresholds.values()).issubset(set(controller.actions.values)))
        for name, weights in models[38].items():
            self.assertTrue(torch.equal(weights, before[38][name]))


if __name__ == '__main__':
    unittest.main()
