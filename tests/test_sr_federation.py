"""FedAvg arithmetic, exact physical-slot scheduling and SR training isolation."""
import copy
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn import DQNConfig, InstantDQNAgent, EpisodicDQNAgent, Transition
from spatial_reuse_dqn.federation import average_local_models, initialize_common_model
from spatial_reuse_dqn.toy_environment import generate_sr_scenario
from spatial_reuse_dqn.toy_experiment import train_spatial_reuse, training_slot_budget


class SpatialReuseFederationTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.config = DQNConfig(architecture='DQA', observation_dim=4, action_count=3,
                                action_values=(-82., -55., -48.), hidden_sizes=(6,),
                                batch_size=1, replay_capacity=16, target_update_interval=2)
        self.scenario = generate_sr_scenario(default_simulation_params(), 2600, seed=0, progress=False)
        self.options = dict(episodes=3, control_slots=7, history_length=4,
                            cca_thresholds_dbm=self.config.action_values,
                            agent_config=self.config, seed=0, progress=False,
                            common_initial_model=True)

    def assert_models_equal(self, left, right):
        for key, tensor in left.state_dict().items():
            torch.testing.assert_close(tensor, right.state_dict()[key], rtol=0, atol=0)

    def test_equal_average_broadcasts_without_touching_local_learning_state(self):
        for architecture in ('DQN', 'DQA'):
            agents = [EpisodicDQNAgent(replace(self.config, architecture=architecture, seed=i)) for i in range(3)]
            saved = []
            for agent, value in zip(agents, (1., 3., 8.)):
                transition = Transition(np.zeros(4, dtype=np.float32), 1, .3,
                                        np.ones(4, dtype=np.float32), False)
                agent.observe(transition)
                agent.end_episode()
                agent.observe(transition)  # An unfinished local sweep must survive.
                with torch.no_grad():
                    for p in agent.online_network.parameters():
                        p.fill_(value)
                    for p in agent.target_network.parameters():
                        p.fill_(-10.)
                saved.append((copy.deepcopy(agent.optimizer.state_dict()),
                              pickle.dumps(agent.replay.state_dict()), agent._action_rng.getstate(),
                              agent.update_count, agent.transition_count, agent.episode_count,
                              agent.pending_transitions, agent.epsilon))
            result = average_local_models(agents)
            self.assertEqual(result['participants'], 3)
            self.assertGreater(result['model_bytes'], 0)
            for agent, before in zip(agents, saved):
                for p in agent.online_network.parameters():
                    torch.testing.assert_close(p, torch.full_like(p, 4.), rtol=0, atol=0)
                self.assert_models_equal(agent.online_network, agent.target_network)
                torch.testing.assert_close(agent.optimizer.state_dict(), before[0], rtol=0, atol=0)
                self.assertEqual((pickle.dumps(agent.replay.state_dict()), agent._action_rng.getstate(),
                                  agent.update_count, agent.transition_count, agent.episode_count,
                                  agent.pending_transitions, agent.epsilon), before[1:])
            with torch.no_grad():
                next(agents[0].online_network.parameters()).add_(7.)
            torch.testing.assert_close(next(agents[1].online_network.parameters()),
                                       torch.full_like(next(agents[1].online_network.parameters()), 4.))

    def test_common_initialization_preserves_separate_rng_streams(self):
        agents = [InstantDQNAgent(replace(self.config, seed=i)) for i in range(3)]
        states = [a._action_rng.getstate() for a in agents]
        reference = copy.deepcopy(agents[0].online_network)
        initialize_common_model(agents)
        for i, agent in enumerate(agents):
            self.assert_models_equal(agent.online_network, reference)
            self.assert_models_equal(agent.target_network, reference)
            self.assertEqual(agent._action_rng.getstate(), states[i])
            self.assertEqual(agent.update_count, 0)
        self.assertNotEqual(states[0], states[1])

    def test_incompatible_or_nonfinite_models_fail_before_any_broadcast(self):
        first = InstantDQNAgent(self.config)
        unchanged = copy.deepcopy(first.online_network)
        for other in (
            InstantDQNAgent(replace(self.config, architecture='DQN')),
            InstantDQNAgent(replace(self.config, hidden_sizes=(7,))),
            InstantDQNAgent(replace(self.config, action_values=(-55., -82., -48.))),
        ):
            with self.assertRaises(ValueError):
                average_local_models([first, other])
            self.assert_models_equal(first.online_network, unchanged)
        other = InstantDQNAgent(self.config)
        with torch.no_grad():
            next(other.online_network.parameters()).fill_(float('nan'))
        with self.assertRaises(ValueError):
            average_local_models([first, other])
        self.assert_models_equal(first.online_network, unchanged)
        with self.assertRaises(ValueError):
            average_local_models([])

    def test_interior_boundaries_keep_full_reward_windows_and_update_cadences(self):
        for pattern in ('InstL', 'EpL'):
            baseline = train_spatial_reuse(self.scenario, learning_pattern=pattern, **self.options)
            for q in (1, 3, 10):
                result = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                             federation_interval_slots=q, **self.options)
                end = result['training_end_slot']
                expected = list(range(4 + q, end + 1, q))
                self.assertEqual([r['slot'] for r in result['federation_events']], expected)
                self.assertEqual([r['training_slot'] for r in result['federation_events']],
                                 list(range(q, end - 4 + 1, q)))
                for record in result['transition_records']:
                    self.assertEqual(record['end_slot'] - record['start_slot'], 7)
                for key in ('episode_decisions', 'episode_updates', 'episode_epsilons', 'episode_end_times'):
                    np.testing.assert_array_equal(result[key], baseline[key])
                np.testing.assert_array_equal(result['cumulative_rewards'], result['episode_rewards'].cumsum(axis=0))

    def test_q100_q500_and_boundary_local_updates_precede_aggregation(self):
        options = dict(self.options, episodes=4, control_slots=100)
        for pattern in ('InstL', 'EpL'):
            for q in (100, 500):
                result = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                             federation_interval_slots=q, **options)
                events = result['federation_events']
                self.assertGreater(len(events), 0)
                self.assertEqual([e['slot'] for e in events],
                                 list(range(4 + q, result['training_end_slot'] + 1, q)))
                for event in events:
                    if pattern == 'InstL':
                        expected = [sum(r['ap'] == ap and r['end_slot'] <= event['slot']
                                        for r in result['transition_records']) for ap in range(3)]
                    else:
                        completed = int(np.count_nonzero(result['episode_end_times'] <= event['time']))
                        expected = [completed] * 3  # batch_size=1; every sweep performs SGD.
                    self.assertEqual(event['update_counts'], tuple(expected))
                if events[-1]['slot'] == result['training_end_slot']:
                    for agent in result['agents']:
                        self.assert_models_equal(agent.online_network, result['agents'][0].online_network)
                        self.assert_models_equal(agent.target_network, agent.online_network)

    def test_splitting_with_noop_aggregation_cannot_change_rewards_or_training(self):
        for pattern in ('InstL', 'EpL'):
            baseline = train_spatial_reuse(self.scenario, learning_pattern=pattern, **self.options)
            with patch('spatial_reuse_dqn.toy_experiment.average_local_models',
                       return_value={'participants': 3, 'model_bytes': 0}):
                split = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                            federation_interval_slots=3, **self.options)
            for key in ('episode_rewards', 'episode_losses', 'cumulative_rewards'):
                np.testing.assert_array_equal(split[key], baseline[key])
            for a, b in zip(split['agents'], baseline['agents']):
                self.assert_models_equal(a.online_network, b.online_network)
                self.assertEqual(a._action_rng.getstate(), b._action_rng.getstate())

    def test_no_round_before_q_and_frozen_probes_do_not_consume_federation_slots(self):
        original = pickle.dumps(self.scenario)
        for pattern in ('InstL', 'EpL'):
            baseline = train_spatial_reuse(self.scenario, learning_pattern=pattern, **self.options)
            late = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                       federation_interval_slots=10000, **self.options)
            self.assertEqual(late['federation_events'], [])
            np.testing.assert_array_equal(late['episode_rewards'], baseline['episode_rewards'])
            plain = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                        federation_interval_slots=3, **self.options)
            probed = train_spatial_reuse(self.scenario, learning_pattern=pattern,
                                         federation_interval_slots=3, probe_start_slot=200,
                                         probe_interval=2, probe_duration=.08, **self.options)
            self.assertEqual(probed['federation_events'], plain['federation_events'])
            np.testing.assert_array_equal(probed['episode_rewards'], plain['episode_rewards'])
            for a, b in zip(probed['agents'], plain['agents']):
                self.assert_models_equal(a.online_network, b.online_network)
        self.assertEqual(pickle.dumps(self.scenario), original)

    def test_default_no_federation_retains_independent_initialization_and_validates_q(self):
        options = dict(self.options)
        options.pop('common_initial_model')
        result = train_spatial_reuse(self.scenario, **options)
        self.assertFalse(result['common_initial_model'])
        self.assertIsNone(result['federation_interval_slots'])
        self.assertEqual(result['federation_events'], [])
        for q in (0, -1, 1.5, True, float('nan')):
            with self.subTest(q=q), self.assertRaises(ValueError):
                train_spatial_reuse(self.scenario, federation_interval_slots=q, **self.options)


if __name__ == '__main__':
    unittest.main()
