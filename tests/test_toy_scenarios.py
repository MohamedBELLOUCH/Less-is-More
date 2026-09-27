"""Fixed-cluster mobility and shared standalone training regression checks."""

import contextlib
import io
import random
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from DQA_architecture import DQA, DQA_Agent
from simulation_parameters import default_simulation_params
from toy_scenarios import fixed_mobile_cluster


class ToyScenarioTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        random.seed(42)
        torch.manual_seed(42)

    def agent(self, env, **options):
        initial = DQA(env.state_dim, env.num_stas * env.num_aps).get_parameters()
        return DQA_Agent(env, initial, epsilon_start=1., **options)

    def test_fixed_membership_separates_policy_response_and_exact_mobility_events(self):
        params = default_simulation_params()
        env, times = fixed_mobile_cluster(params, 300)
        self.assertEqual((env.num_stas, env.num_aps), (3, 3))
        self.assertEqual(len(times), 301)
        np.testing.assert_allclose(np.diff(times), .01 + 3**3 / 4000)
        self.assertEqual(env.time_step, .01)
        self.assertEqual(env.response_time, .01 + 3**3 / 4000)
        self.assertTrue(all(ap.is_active(times[-1]) for ap in env.aps))
        params['sta_base_params']['data_rates'].append(999)
        self.assertNotIn(999, default_simulation_params()['sta_base_params']['data_rates'])
        event_count = 0
        for sta in env.stas:
            self.assertTrue(sta.is_active(times[-1]))
            self.assertIs(sta._mobility.field, env.stas[0]._mobility.field)
            self.assertEqual(sta._mobility.alpha_6, params['alpha_6'])
            self.assertEqual(sta._mobility.field.alpha_7, params['alpha_7'])
            positions = np.array(list(sta.trajectory.values()))
            xmin, xmax, ymin, ymax = sta.area
            self.assertTrue(np.all((positions >= [xmin, ymin]) & (positions <= [xmax, ymax])))
            np.testing.assert_allclose(np.linalg.norm(np.diff(positions, axis=0), axis=1), params['alpha_6'])
            for t in sta.trajectory:
                self.assertLessEqual(t, times[-1])
            self.assertEqual(sta.time_step, .01)
            event_count += len(positions) - 1
        self.assertGreater(event_count, 0)
        self.assertTrue(any(t not in times for sta in env.stas for t in sta.trajectory))

    def test_vectorized_values_match_explicit_action_evaluation_and_ties(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 3)
        agent = self.agent(env)
        states = torch.from_numpy(np.stack([env._get_state(t) for t in times]).astype(np.float32))
        with torch.no_grad():
            expected = torch.stack([torch.cat([
                agent.policy_net(s[None], torch.from_numpy(agent.action_representation(a))[None]).flatten()
                for a in range(agent.action_space_size)
            ]) for s in states])
            actual = agent._all_action_values(agent.policy_net, states)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(agent.select_action(states[0].numpy(), False), int(expected[0].argmax()))
        with torch.no_grad():
            for parameter in agent.policy_net.parameters():
                parameter.zero_()
        self.assertEqual(agent.select_action(states[0].numpy(), False), 0)

    def test_training_records_all_transitions_at_the_next_physical_time(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 80)
        env.reset = Mock(wraps=env.reset)
        original_state = env._get_state
        states = []
        def capture(t):
            state = original_state(t)
            states.append((t, state.copy()))
            return state
        env._get_state = capture
        agent = self.agent(env, batch_size=4)
        original_parameters = agent.get_parameters()
        trajectories = [np.array(list(sta.trajectory.values())) for sta in env.stas]
        with contextlib.redirect_stdout(io.StringIO()):
            rewards = agent.train(2, 40, decision_times=times)
        self.assertEqual(len(rewards), 2)
        self.assertTrue(np.isfinite(rewards).all())
        self.assertEqual(len(agent.replay_buffer), 80)
        self.assertEqual(agent.step_count, 77)
        self.assertLess(agent.epsilon, 1.)
        self.assertEqual(agent.training_end_time, times[-1])
        env.reset.assert_called_once_with(times[0])
        # Each step asks for a reward-state at t and then a next-state at t+1.
        for i, transition in enumerate(agent.replay_buffer.buffer):
            self.assertEqual(states[2 * i + 2][0], times[i + 1])
            np.testing.assert_array_equal(transition[3], states[2 * i + 2][1])
            if i < 79:
                np.testing.assert_array_equal(transition[3], agent.replay_buffer.buffer[i + 1][0])
        self.assertTrue(any(not torch.equal(value, original_parameters[key])
                            for key, value in agent.get_parameters().items()))
        for sta, original in zip(env.stas, trajectories):
            np.testing.assert_array_equal(list(sta.trajectory.values()), original)

    def test_reset_action_and_rssi_helpers_are_time_aware(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 100)
        env.step(0, times[0])
        self.assertEqual(env.aps[0].load, 3)
        env.reset(times[-1])
        self.assertTrue(all(sta.connected_ap is None for sta in env.stas))
        self.assertTrue(all(ap.load == 0 for ap in env.aps))
        env.set_action(26, times[-1])
        self.assertEqual(env.aps[2].load, 3)
        self.assertTrue(all(sta.association_history[-1][0] == times[-1] for sta in env.stas))
        association = env.get_max_rssi_association_matrix(times[-1])
        for i, sta in enumerate(env.stas):
            expected = np.argmax([ap.calculate_rssi(sta.get_position(times[-1])) for ap in env.aps])
            self.assertEqual(int(association[i].argmax()), expected)
        for action in [-1, 27, True, 1.5]:
            with self.assertRaises(ValueError):
                env.set_action(action, times[-1])

    def test_training_rejects_incomplete_or_nonmonotone_timeline(self):
        env, times = fixed_mobile_cluster(default_simulation_params(), 3)
        agent = self.agent(env)
        for invalid in [times[:-1], [0, .1, .1, .2], [0, .1, np.inf, .2]]:
            with self.assertRaises(ValueError):
                agent.train(1, 3, decision_times=invalid)


if __name__ == '__main__':
    unittest.main()
