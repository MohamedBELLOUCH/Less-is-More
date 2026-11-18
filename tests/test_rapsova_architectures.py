from scenario_generation import generate_and_save_scenario
"""Per-class architecture selection stays consistent across generation and training."""

import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from architectures import architecture_classes, class_architectures, make_q_network
from DQA_architecture import DQA_Subcontroller
from nodes import AP, STA
from qdb import QDBMS
from scenario_generation import decision_times
from simulation import simulate_collaboration
from wlan_parameters import default_simulation_params
from test_simulations import XI


def mixed_scenario(interactions=60, episode_length=10):
    params = default_simulation_params()
    aps, stas, controllers, times, clusters = [], [], {}, {}, {0: {}}
    for cluster, (n, m) in enumerate([(2, 2), (4, 3), (6, 3)]):
        ap_ids = list(range(len(aps), len(aps) + m))
        sta_ids = list(range(len(stas), len(stas) + n))
        aps.extend(AP(i, [i + 1, 0], [[0, 1000]], 5.19, 40, 20, -174, 0, 40)
                   for i in ap_ids)
        for i in ap_ids:
            aps[i].cluster_membership_history = {0: cluster}
        stas.extend(STA(i, 0, 1000, (1, 10, 1, 10), [10, 30, 50], 1, .9, delta=0)
                    for i in sta_ids)
        clusters[0][cluster] = {}
        for interval in range(2):
            first = interval * interactions
            key = (0, cluster, interval)
            # Deliberately use old DQA templates; simulation must select each class.
            controllers[key] = DQA_Subcontroller(key, first, first + interactions - 1,
                                                 sta_ids, ap_ids, interactions,
                                                 episode_length=episode_length)
            clusters[0][cluster][interval] = [sta_ids, ap_ids]
            for t in range(first, first + interactions):
                times.setdefault(t, []).append(key)
    return {'simulation_params': params, 'STAs': stas, 'APs': aps,
            'subcontrollers_agents': controllers, 'decision_times_dict': times,
            'Free_STAs': {t: [] for t in times}, 'Clusters': clusters}


class RAPSOVAArchitectureTests(unittest.TestCase):
    def setUp(self):
        random.seed(6)
        np.random.seed(6)
        torch.manual_seed(6)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

    def test_threshold_boundaries_all_classes_and_explicit_overrides(self):
        params = default_simulation_params()
        # Boundary fixtures are independent of the user's editable experiment defaults.
        params.update(zeta_small=32, zeta_high=243)
        expected = {
            (2, 2): 'DQN', (2, 3): 'DQN', (3, 2): 'DQN', (3, 3): 'DQN',
            (4, 2): 'DQN', (4, 3): 'DQA', (5, 2): 'DQN', (5, 3): 'DQA',
            (6, 2): 'DQA', (6, 3): 'AQL', (7, 2): 'DQA', (7, 3): 'AQL',
        }
        self.assertEqual(class_architectures(params), expected)
        params.update(controller_capacity=(4, 2), zeta_small=4, zeta_high=8)
        self.assertEqual(class_architectures(params),
                         {(2, 2): 'DQN', (3, 2): 'DQA', (4, 2): 'AQL'})
        for name in ('DQA', 'DQN', 'AQL'):
            self.assertEqual(set(class_architectures(params, name).values()), {name})
        params['architecture'] = 'DQA'
        self.assertEqual(set(class_architectures(params).values()), {'DQA'})
        self.assertEqual(class_architectures(params, 'rapsova')[(4, 2)], 'AQL')

    def test_invalid_thresholds_fail_before_models_or_scenarios_are_created(self):
        for small, high in [(0, 243), (-1, 243), (244, 243), (True, 243),
                            (32.5, 243), (32, float('inf')), (32, '243')]:
            params = default_simulation_params()
            params.update(zeta_small=small, zeta_high=high)
            with self.subTest(small=small, high=high):
                with patch('qdb.make_q_network') as network, self.assertRaisesRegex(ValueError, 'zeta_small'):
                    QDBMS(7, 3, zeta_small=small, zeta_high=high)
                network.assert_not_called()
                with patch('scenario_generation.field_from_params') as timeline, self.assertRaises(ValueError):
                    generate_and_save_scenario(params, save=False)
                timeline.assert_not_called()

    def test_database_models_match_all_classes_including_both_aql_networks(self):
        params = default_simulation_params()
        database = QDBMS(7, 3, zeta_small=params['zeta_small'], zeta_high=params['zeta_high'])
        self.assertEqual(database.architectures, class_architectures(params))
        for pair, name in database.architectures.items():
            model = make_q_network(*pair, name)
            payload = database.request_model(pair)
            model.update_parameters(payload[0][0])
            if name == 'AQL':
                self.assertTrue(any(key.startswith('critic.') for key in payload[0][0]))
                self.assertTrue(any(key.startswith('proposal.') for key in payload[0][0]))
            payload[2] = 10.
            database.upload_strategy_2(pair, payload)
            original = database.request_model(pair)
            next(iter(payload[0][0].values())).add_(100.)
            for key, value in database.request_model(pair)[0][0].items():
                torch.testing.assert_close(value, original[0][0][key])

    def test_both_generators_select_per_class(self):
        params = default_simulation_params()
        params['simulation_time_horizon'] = 1.0
        selected = class_architectures(params)
        stas, aps, sta_groups, ap_groups = [], [], [], []
        records, clusters = {0: {}}, {0: {}}
        for i, (n, m) in enumerate(selected):
            group_s = [SimpleNamespace(sta_id=j) for j in range(len(stas), len(stas)+n)]
            group_a = [SimpleNamespace(ap_id=j, cluster_membership_history={})
                       for j in range(len(aps), len(aps)+m)]
            stas.extend(group_s)
            aps.extend(group_a)
            sta_groups.append(group_s)
            ap_groups.append(group_a)
            records[0][i] = {0: [(n, m), 0., 0., 1.]}
            clusters[0][i] = {0: [[s.sta_id for s in group_s], [a.ap_id for a in group_a]]}
        with patch('scenario_generation.scenario_generation',
                   return_value=(records, clusters, {0.: [], 1.: []}, [0.])):
            legacy = decision_times(stas, aps, params)[2]

        class Timeline:
            def __iter__(self):
                yield 0., stas, aps
        timeline = Timeline()
        timeline.stas, timeline.aps = stas, aps
        with patch('scenario_generation.field_from_params', return_value=None), \
             patch('scenario_generation.scenario_initialization', return_value=(stas, aps)), \
             patch('scenario_generation.scenario_generation',
                   return_value=(records, clusters, {0.: [], 1.: []}, [0.])):
            incremental = generate_and_save_scenario(params, save=False)['subcontrollers_agents']
        for controllers in (legacy, incremental):
            self.assertEqual(len(controllers), 12)
            for controller in controllers.values():
                self.assertEqual(controller.architecture, selected[controller.MDP_class])

    def test_mixed_true_training_uploads_and_inheritance_preserve_source_scenario(self):
        scenario = mixed_scenario()
        original = pickle.dumps(scenario)
        for raw in (False, True):
            with self.subTest(raw=raw):
                database = QDBMS(7, 3)
                with patch('simulation.QDBMS', return_value=database), \
                     patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
                    result = simulate_collaboration(
                        scenario, raw=raw,
                        threshold_sequences={pair: [0.] * 3 for pair in database.architectures},
                        max_thresholds=dict.fromkeys(database.architectures, 0.),
                    )
                for controller in result[5].values():
                    name = database.architectures[controller.MDP_class]
                    model_class, agent_class, _ = architecture_classes(name)
                    self.assertIsInstance(controller.agent, agent_class)
                    self.assertIsInstance(controller.agent.policy_net, model_class)
                    self.assertGreater(controller.agent.step_count, 0)
                    self.assertEqual(len(controller.rewards_history), 60)
                    self.assertTrue(np.isfinite(controller.rewards_history).all())
                    if controller.identifier[2] == 1:
                        self.assertEqual(controller.associated_values[0], 60)
                    make_q_network(*controller.MDP_class, name).update_parameters(
                        database.request_model(controller.MDP_class)[0][0])
                if raw:
                    self.assertEqual(result[0], 6)
        self.assertEqual(pickle.dumps(scenario), original)

    def test_approximate_mixed_models_have_no_training_updates(self):
        scenario = mixed_scenario(interactions=4, episode_length=2)
        for raw in (False, True):
            with patch('rl_common.Simulator1D') as simulator, \
                 patch('simulation.tqdm', side_effect=lambda times, **kwargs: times):
                simulator.return_value.sim_path.return_value = np.array([8., 10.])
                result = simulate_collaboration(
                    scenario, raw=raw, approximate=True, Xi=XI,
                    threshold_sequences={pair: [0.] * 3 for pair in class_architectures(scenario['simulation_params'])},
                    max_thresholds=dict.fromkeys(class_architectures(scenario['simulation_params']), 0.),
                )
            for controller in result[5].values():
                name = class_architectures(scenario['simulation_params'])[controller.MDP_class]
                self.assertEqual(controller.agent.architecture, name)
                self.assertEqual(controller.agent.step_count, 0)


if __name__ == '__main__':
    unittest.main()
