"""Frozen network inference must use committed QDB models and common demand draws."""

import copy
import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from simulation import simulate_collaboration
from cluster_environment import Cluster_Environment
from network_evaluation import (evaluate_network_policies, network_evaluation_window,
                                _network_metrics, _cluster_fairness, _cluster_partitions)
from qdb import QDBMS
from architectures import class_architectures
from rl_common import QLearningAgent
from test_rapsova_architectures import mixed_scenario
from test_simulations import make_scenario


class NetworkEvaluationTests(unittest.TestCase):
    def setUp(self):
        random.seed(8)
        np.random.seed(8)
        torch.manual_seed(8)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_cutoff_qdb_excludes_unuploaded_local_updates_and_uses_database_action(self):
        scenario = make_scenario(interactions=60, episode_length=10)
        scenario['simulation_params']['architecture'] = 'DQN'
        # First scheduled uploads are at t=59, after the chosen training cutoff.
        database = QDBMS(2, 2, architecture='DQN')
        params = database.QDB[2, 2][0][0]
        for tensor in params.values():
            tensor.zero_()
        params['network.4.bias'][3] = 10.  # QDB always selects action 3.
        original = copy.deepcopy(params)
        with patch('simulation.QDBMS', return_value=database), \
             patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            result = simulate_collaboration(scenario, threshold_sequences={(2, 2): [0., 0.]}, horizon=52, return_qdb=True)
        self.assertEqual(len(result), 9)
        qdb = result[-1]
        self.assertEqual(qdb.training_steps, 52)
        self.assertEqual(qdb.training_end_time, 51.)
        self.assertEqual(result[0], 0)
        self.assertEqual(qdb.QDB[2, 2][1], 0)
        for key in original:
            torch.testing.assert_close(qdb.QDB[2, 2][0][0][key], original[key])
        # Make local templates deliberately unusable: only their schedule is needed.
        for controller in scenario['subcontrollers_agents'].values():
            controller.agent = SimpleNamespace(policy_net='Must never load local weights')
        before_db, before_nodes = pickle.dumps(qdb), pickle.dumps(result[3:5])
        with patch.object(QLearningAgent, 'train_step', side_effect=AssertionError('Frozen')):
            comparison = evaluate_network_policies(scenario, qdb, initial_nodes=result[3:5], progress=False)
        self.assertEqual(pickle.dumps(qdb), before_db)
        self.assertEqual(pickle.dumps(result[3:5]), before_nodes)
        self.assertEqual(comparison['RAPSOVA']['evaluation_start_time'], 52.)
        self.assertEqual(comparison['RAPSOVA']['evaluation_end_time'], 62.)
        for row in comparison['RAPSOVA']['history']:
            self.assertTrue(all(action == 3 for action in row['cluster_actions'].values()))
        self.assertEqual(comparison['RAPSOVA']['qdb_training_interactions'][2, 2], 0)

    def test_mixed_qdb_models_are_frozen_and_metrics_share_global_network_inputs(self):
        scenario = mixed_scenario(interactions=70, episode_length=10)
        horizons = dict.fromkeys(class_architectures(scenario['simulation_params']), 3)
        with patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
            result = simulate_collaboration(scenario, threshold_sequences={p: [0.] * h for p, h in horizons.items()},
                                        horizon=71, max_thresholds=dict.fromkeys(horizons, 0.), return_qdb=True)
        qdb = result[-1]
        before = pickle.dumps((qdb, scenario, result[3:5]))
        numpy_before, python_before, torch_before = np.random.get_state(), random.getstate(), torch.get_rng_state()
        with patch('network_evaluation._frozen_agent', wraps=__import__('network_evaluation')._frozen_agent) as factory, \
             patch.object(Cluster_Environment, 'step', side_effect=AssertionError('No reward or training')), \
             patch.object(qdb, 'upload_strategy_2', side_effect=AssertionError('No QDB updates')):
            comparison = evaluate_network_policies(scenario, qdb, initial_nodes=result[3:5], progress=False)
        self.assertEqual(factory.call_count, 3)  # Cache one frozen agent per encountered class.
        self.assertEqual(pickle.dumps((qdb, scenario, result[3:5])), before)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
        self.assertEqual(random.getstate(), python_before)
        torch.testing.assert_close(torch.get_rng_state(), torch_before)
        frozen = comparison['RAPSOVA']['frozen_agents']
        self.assertEqual({a.architecture for a in frozen.values()}, {'DQA', 'DQN', 'AQL'})
        for pair, agent in frozen.items():
            self.assertEqual(agent.step_count, 0)
            self.assertEqual(len(agent.replay_buffer), 0)
            self.assertEqual(agent.epsilon, 0.)
            self.assertFalse(agent.policy_net.training)
            self.assertTrue(all(not p.requires_grad for p in agent.policy_net.parameters()))
            self.assertFalse(agent.optimizer.state)
            if agent.architecture == 'AQL':
                self.assertFalse(agent.proposal_optimizer.state)
            for key, value in agent.get_parameters().items():
                torch.testing.assert_close(value, qdb.QDB[pair][0][0][key], rtol=0, atol=0)
        for rap, baseline in zip(comparison['RAPSOVA']['history'], comparison['Max-RSSI']['history']):
            self.assertEqual(len(rap['sta_ids']), 12)
            self.assertEqual(len(rap['ap_ids']), 8)
            np.testing.assert_array_equal(rap['required_rates_mbps'], baseline['required_rates_mbps'])
            for row in (rap, baseline):
                loads = np.array([sum(rate for ap_id, rate in zip(row['associations'], row['required_rates_mbps'])
                                      if ap_id == current) for current in row['ap_ids']])
                np.testing.assert_array_equal(row['ap_demands_mbps'], loads)
                indices = []
                by_id = dict(zip(row['ap_ids'], loads))
                for group, value in row['cluster_jain_indices'].items():
                    cluster_loads = np.array([by_id[ap_id] for ap_id in group])
                    expected = (cluster_loads.sum()**2 / (len(group) * np.square(cluster_loads).sum())
                                if np.any(cluster_loads) else 1.)
                    self.assertAlmostEqual(value, expected)
                    indices.append(expected)
                self.assertEqual(len(indices), 3)
                self.assertAlmostEqual(row['jain_index'], np.mean(indices))
                self.assertEqual(row['mean_throughput_mbps'], row['sta_throughputs_mbps'].mean())
            self.assertEqual(set(rap['cluster_jain_indices']), set(baseline['cluster_jain_indices']))
        for measured in comparison.values():
            self.assertEqual(measured['window_mean_throughput_mbps'],
                             measured['evaluation_mean_throughputs_mbps'].mean())
            self.assertEqual(measured['mean_jain_index'], measured['evaluation_jain_indices'].mean())

    def test_window_boundaries_and_insufficient_scenario_fail_before_inference(self):
        scenario = {'decision_times_dict': {t: [] for t in [0., .1, .12, .2, .35, .6]}, 'stopping_time': .6}
        start, end, times = network_evaluation_window(scenario, 2, .23)
        self.assertEqual(start, .12)
        self.assertEqual(end, .35)
        np.testing.assert_array_equal(times, [.12, .2])
        for steps, duration in [(0, 1), (True, 1), (1.5, 1), (6, .1), (2, 0), (2, np.nan), (2, 10)]:
            with self.subTest(steps=steps, duration=duration), self.assertRaises(ValueError):
                network_evaluation_window(scenario, steps, duration)
        qdb = QDBMS(2, 2)
        with self.assertRaisesRegex(ValueError, 'true training'):
            evaluate_network_policies(scenario, qdb, initial_nodes=([], []))

    def test_global_load_metric_and_no_active_nodes(self):
        aps = [SimpleNamespace(ap_id=1, bandwidth=20), SimpleNamespace(ap_id=2, bandwidth=20)]
        stas = [SimpleNamespace(connected_ap=aps[0]), SimpleNamespace(connected_ap=aps[0]),
                SimpleNamespace(connected_ap=aps[1])]
        with patch.object(Cluster_Environment, '_get_link_sinrs_db', return_value=np.zeros((2, 3))):
            rates, loads, fairness, _ = _network_metrics(
                stas, aps, np.array([10., 30., 50.]), 0., ap_clusters=[(1, 2)])
        np.testing.assert_array_equal(rates, [10., 10., 20.])
        np.testing.assert_array_equal(loads, [40., 50.])
        self.assertAlmostEqual(fairness, 90**2 / (2*(40**2 + 50**2)))
        self.assertEqual(_network_metrics([], aps, np.array([]), 0., ap_clusters=[(1, 2)])[2], 1.)
        self.assertTrue(np.isnan(_network_metrics(
            stas, [], np.array([10., 30., 50.]), 0., ap_clusters=[])[2]))

    def test_equal_cluster_average_differs_from_pooled_or_ap_weighted_jain(self):
        loads = np.array([10., 0., 30., 30., 30.])
        mean, indices = _cluster_fairness(range(5), loads, [(0, 1), (2, 3, 4)])
        self.assertEqual(indices, {(0, 1): .5, (2, 3, 4): 1.})
        self.assertEqual(mean, .75)
        self.assertNotAlmostEqual(mean, loads.sum()**2 / (5 * np.square(loads).sum()))
        self.assertNotAlmostEqual(mean, (.5 * 2 + 1. * 3) / 5)
        # Idle clusters still count equally, and a one-AP cluster has index 1.
        self.assertEqual(_cluster_fairness(range(3), [0., 0., 50.], [(0, 1), (2,)])[0], 1.)
        self.assertTrue(np.isnan(_cluster_fairness([], [], [])[0]))
        for invalid in [[(0, 1), (1, 2)], [(0, 1)], [(0, 1, 2), ()]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _cluster_fairness(range(3), [10., 20., 30.], invalid)

    def test_saved_partition_uses_decision_indices_and_changes_with_ap_activity(self):
        # No manageable controllers are needed: idle/free-only clusters are included.
        aps = [SimpleNamespace(ap_id=0, cluster_membership_history={0: 0, 2: 0, 3: 0},
                               is_active=lambda t: True),
               SimpleNamespace(ap_id=1, cluster_membership_history={0: 1, 3: 0},
                               is_active=lambda t: t != .15)]
        scenario = {'APs': aps}
        self.assertEqual(_cluster_partitions(scenario, [.1, .15, .2], first_step=1),
                         [((0,), (1,)), ((0,),), ((0, 1),)])
        # The same active AP set can recur with a different partition.
        aps[0].cluster_membership_history = {}
        with self.assertRaisesRegex(ValueError, 'Missing saved cluster membership'):
            _cluster_partitions(scenario, [.1], first_step=1)

    def test_dynamic_active_population_and_free_sta_fallback_use_saved_events(self):
        scenario = make_scenario(interactions=10, episode_length=2)
        stas, aps = scenario['STAs'][:3], scenario['APs'][:2]
        stas[0].sojourn_period = 2.
        stas[2].arrival_time = 1.25
        aps[0].activation_durations = [[0., 3.]]
        aps[1].activation_durations = [[0., 2.]]
        controller = scenario['subcontrollers_agents'][0, 0, 0]
        scenario.update(STAs=stas, APs=aps, stopping_time=4.,
                        subcontrollers_agents={(0, 0, 0): controller},
                        decision_times_dict={0.: [], 1.: [(0, 0, 0)], 1.25: [], 2.: [], 3.: [], 4.: []},
                        Free_STAs={1.25: [(0, 0), (1, 0), (2, 0)],
                                   2.: [(1, 0), (2, 0)], 3.: [(1, None), (2, None)]})
        qdb = QDBMS(2, 2)
        qdb.training_steps, qdb.training_end_time, qdb.approximate_rewards = 1, 0., False
        result = evaluate_network_policies(scenario, qdb, initial_nodes=(stas, aps), duration=3., progress=False)
        for method in result.values():
            np.testing.assert_array_equal(method['evaluation_times'], [1., 1.25, 2., 3.])
            self.assertEqual([len(h['sta_ids']) for h in method['history']], [2, 3, 2, 2])
            self.assertEqual([len(h['ap_ids']) for h in method['history']], [2, 2, 1, 0])
            self.assertEqual(method['history'][-1]['associations'], (None, None))
            self.assertEqual(method['history'][-1]['mean_throughput_mbps'], 0.)
            self.assertEqual(method['fairness_valid_steps'], 3)
        self.assertEqual(result['RAPSOVA']['history'][1]['associations'], (0, 0, 0))
        self.assertEqual(result['RAPSOVA']['history'][2]['associations'], (0, 0))

    def test_class_responses_are_processed_between_common_grid_measurements(self):
        scenario = make_scenario(interactions=10, episode_length=2)
        identifier = (0, 0, 0)
        stas, aps = scenario['STAs'][:2], scenario['APs'][:2]
        for sta in stas:
            sta.data_rates = [10., 30., 50.]
            sta.assign_to_ap(aps[0], 0.)
        # (n,m)=(2,2) gives 1 + 2**2 / 4000 = 1.001 seconds.
        response_times = [0., 1.001, 2.002, 3.003]
        master_times = sorted({0., .25, 1., 1.5, 2., 3., 4., *response_times})
        scenario.update(
            STAs=stas, APs=aps, stopping_time=4., response_time_model='action_space_v1',
            subcontrollers_agents={identifier: scenario['subcontrollers_agents'][identifier]},
            decision_times_dict={t: [identifier] if t in response_times else [] for t in master_times},
            Free_STAs={t: [] for t in master_times})
        scenario['simulation_params'].update(time_step=1., architecture='DQN')
        # The partition changes at a physical event, between grid measurements.
        aps[0].cluster_membership_history = {0: 0}
        aps[1].cluster_membership_history = {0: 1, master_times.index(1.5): 0}
        qdb = QDBMS(2, 2, architecture='DQN')
        for value in qdb.QDB[2, 2][0][0].values():
            value.zero_()
        qdb.QDB[2, 2][0][0]['network.4.bias'][3] = 10.
        qdb.training_steps, qdb.training_end_time, qdb.approximate_rewards = 1, 0., False
        before = pickle.dumps((qdb, stas, aps))
        import network_evaluation
        with patch('network_evaluation.basic_association_decision',
                   wraps=network_evaluation.basic_association_decision) as max_rssi, \
                patch.object(QLearningAgent, 'train_step', side_effect=AssertionError('Frozen')):
            result = evaluate_network_policies(
                scenario, qdb, initial_nodes=(stas, aps), duration=3., progress=False)
        self.assertEqual(pickle.dumps((qdb, stas, aps)), before)
        self.assertEqual([call.args[2] for call in max_rssi.call_args_list], [1., 2., 3.])
        rap, baseline = result['RAPSOVA'], result['Max-RSSI']
        np.testing.assert_array_equal(rap['evaluation_times'], [1., 2., 3.])
        np.testing.assert_array_equal(rap['inference_times'], response_times[1:])
        np.testing.assert_array_equal(baseline['inference_times'], [1., 2., 3.])
        self.assertEqual([row['associations'] for row in rap['history']], [(0, 0), (1, 1), (1, 1)])
        self.assertTrue(all(row['cluster_actions'] == {identifier: 3}
                            for row in rap['inference_history']))
        self.assertEqual([set(row['cluster_jain_indices']) for row in rap['history']],
                         [{(0,), (1,)}, {(0, 1)}, {(0, 1)}])
        for first, second in zip(rap['history'], baseline['history']):
            np.testing.assert_array_equal(first['required_rates_mbps'], second['required_rates_mbps'])
        for method in result.values():
            self.assertEqual(method['window_mean_throughput_mbps'],
                             np.mean(method['evaluation_mean_throughputs_mbps']))
            self.assertEqual(method['mean_jain_index'], np.mean(method['evaluation_jain_indices']))

    def test_inactive_links_disconnect_at_physical_events_without_extra_responses(self):
        scenario = make_scenario(interactions=10, episode_length=2)
        stas, aps = scenario['STAs'][:1], scenario['APs'][:2]
        aps[1].activation_durations = [[0., 1.5]]
        stas[0].assign_to_ap(aps[1], 0.)
        scenario.update(
            STAs=stas, APs=aps, stopping_time=4., response_time_model='action_space_v1',
            subcontrollers_agents={}, decision_times_dict={t: [] for t in [0., .25, 1., 1.5, 2., 3., 4.]},
            Free_STAs={})
        scenario['simulation_params']['time_step'] = 1.
        qdb = QDBMS(2, 2)
        qdb.training_steps, qdb.training_end_time, qdb.approximate_rewards = 1, 0., False
        result = evaluate_network_policies(scenario, qdb, initial_nodes=(stas, aps), duration=3., progress=False)
        rap = result['RAPSOVA']
        self.assertEqual([row['associations'] for row in rap['history']], [(1,), (None,), (None,)])
        self.assertEqual(len(rap['inference_times']), 0)
        self.assertEqual(len(result['Max-RSSI']['inference_times']), 3)
        self.assertEqual(result['Max-RSSI']['history'][1]['associations'], (0,))


if __name__ == '__main__':
    unittest.main()
