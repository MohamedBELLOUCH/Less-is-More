"""SR calibration clocks, simultaneous uploads, reward features and resumption."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model_calibration import sr

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ROOT / 'Model calibration/sr_simulation_parameters.json'


def tiny_params():
    params = sr.load_parameters(PARAMETERS)
    params['controller_capacity'] = [4, 2]
    params['calibration'].update(channels=['38'], beta_1=3, beta_2=2, Q=8,
                                  episode_length=2, history_length=3)
    params['calibration']['agent_config'].update(hidden_sizes=[4], batch_size=2,
                                                replay_capacity=12, target_update_interval=3)
    return params


def fixed_pairs(params, n, m, alpha_1, *, rng):
    # A tiny predetermined geometry, not the user's scenario-generation run.
    assert (n, m) == (4, 2)
    sites = np.array([[10., 10.], [30., 30.]])
    pair = {'ap_positions': sites, 'sta_regions': [(8., 12., 8., 12.)] * 2
            + [(28., 32., 28., 32.)] * 2, 'ap_indices': np.array([0, 1])}
    return {'pairs': [pair], 'all_ap_positions': sites, 'alpha_1': alpha_1}


class SRCalibrationTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def assert_models_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

    def test_shared_clock_episode_sums_average_history_and_state_continuity(self):
        params = tiny_params()
        with patch.object(sr, 'generate_cluster_pairs', side_effect=fixed_pairs) as pairs:
            branch = sr._make_branch(params, '38', 0)
        pairs.assert_called_once()
        controller, env = branch['controller'], branch['association_environment']
        for ap in env.aps:
            self.assertEqual(ap.central_freq, params['channel_freqs']['38'])
            self.assertTrue(ap.is_active(controller.end_time))
        initial = sr._state(controller.global_models['38'])
        for agent in controller.agents.values():
            self.assert_models_equal(sr._state(agent), initial)
        # Deterministic slot rewards let us verify sums, first rewards, the
        # boundary ordering and all simultaneous APs' common incoming history.
        observations = {}
        visited = []

        def observe(key):
            return observations.get(key, np.zeros(3, dtype=np.float32)).copy()

        def radio_step(t, stas, aps, thresholds, **kwargs):
            slot = int(round(t / controller.dt))
            counts = tuple(a.transition_count for a in controller.agents.values())
            self.assertEqual(counts, (slot, slot))  # No AP trained ahead of this shared radio step.
            self.assertEqual(set(controller.visits.values()), {slot + 1})
            visited.append(slot)
            values = {('ap', a.ap_id): float(slot + 1 + a.ap_id * 10) for a in aps}
            for sta in stas:
                owner = int(sta.connected_ap.ap_id)
                # Selection rotates over an AP and its STAs; each gets its owner's reward.
                values['sta', sta.sta_id] = float(slot + 1 + owner * 10)
                expected = max(aps, key=lambda a: a.calculate_rssi(sta.get_position(t)))
                self.assertEqual(sta.connected_ap.ap_id, expected.ap_id)
            for key in values:
                observations[key] = np.full(3, (slot + 1) / 100, dtype=np.float32)
            return {'device_rates_mbps': values, 'time': t}

        with patch.object(controller.environment, 'observation', side_effect=observe), \
             patch.object(controller.environment, 'step', side_effect=radio_step):
            first = sr._train_round(branch, 0)
            expected = np.array([[3., 7., 11., 15.], [23., 27., 31., 35.]])
            np.testing.assert_array_equal(first['episode_rewards'], expected)
            self.assertEqual(first['X'][:2], [0., 0.])
            self.assertEqual(first['outgoing_history'], [35., 19.])
            self.assertEqual(first['transition_counts'], {0: 8, 1: 8})
            self.assert_models_equal(first['initial_global_parameters'], initial)
            for key in initial:
                mean = torch.stack([first['local_parameters'][i][key] for i in (0, 1)]).mean(0)
                torch.testing.assert_close(first['global_parameters'][key], mean, rtol=0, atol=0)
            for ap_id, agent in controller.agents.items():
                self.assert_models_equal(sr._state(agent), first['global_parameters'])
                self.assert_models_equal(agent.target_network.state_dict(), first['global_parameters'])
                self.assertEqual(len(agent.replay), 8)
                self.assertEqual(agent.update_count, 7)
                self.assertAlmostEqual(agent.epsilon, np.exp(-.004*8))
                self.assertTrue(agent.optimizer.state)
            # Stored uploads are independent copies, unaffected by later training.
            copies = deepcopy(first['local_parameters'])
            second = sr._train_round(branch, 1)
        self.assertEqual(visited, list(range(16)))
        self.assertEqual(second['X'][:2], [35., 19.])
        np.testing.assert_array_equal(second['episode_rewards'], expected + 16)
        self.assertEqual(second['outgoing_history'], [51., 35.])
        self.assert_models_equal(second['initial_global_parameters'], first['global_parameters'])
        for i, agent in controller.agents.items():
            self.assertEqual(agent.transition_count, 16)
            self.assertEqual(agent.update_count, 15)
            self.assertEqual(len(agent.replay), 12)
            self.assertAlmostEqual(agent.epsilon, np.exp(-.004*16))
            self.assert_models_equal(first['local_parameters'][i], copies[i])
        self.assertEqual(controller.last_finished_slot, 15)
        self.assertAlmostEqual(second['time_s'], .16)

    def test_checkpoint_restores_radio_learning_and_rng_exactly(self):
        with patch.object(sr, 'generate_cluster_pairs', side_effect=fixed_pairs):
            branch = sr._make_branch(tiny_params(), '38', 0)
        sr._train_round(branch, 0)  # Only eight slots on the tiny fixed geometry.
        restored = pickle.loads(pickle.dumps(branch))
        direct, resumed = sr._train_round(branch, 1), sr._train_round(restored, 1)
        np.testing.assert_array_equal(direct['episode_rewards'], resumed['episode_rewards'])
        self.assert_models_equal(direct['global_parameters'], resumed['global_parameters'])
        self.assertEqual(direct['epsilons'], resumed['epsilons'])
        self.assertIs(restored['rounds'], restored['controller'].round_records)

    def test_new_breadth_resets_agents_but_samples_only_one_cluster_and_field(self):
        params = tiny_params()
        with patch.object(sr, 'generate_cluster_pairs', side_effect=fixed_pairs) as pairs:
            first = sr._make_branch(params, '38', 0)
            second = sr._make_branch(params, '38', 1)
        self.assertEqual(pairs.call_count, 2)
        self.assertNotEqual(first['field'].points.tolist(), second['field'].points.tolist())
        a = sr._state(first['controller'].global_models['38'])
        b = sr._state(second['controller'].global_models['38'])
        self.assertTrue(any(not torch.equal(a[key], b[key]) for key in a))
        for branch in (first, second):
            self.assertEqual(branch['controller'].x1, 0.)
            for agent in branch['controller'].agents.values():
                self.assertEqual(agent.transition_count, 0)
                self.assertEqual(agent.epsilon, 1.)

    def test_one_dataset_row_per_ap_same_incoming_history_and_resume(self):
        params = tiny_params()

        def make_branch(config, channel, p):
            return {'p': p, 'rounds': []}

        def round_(branch, q):
            p = branch['p']
            reward = np.array([[1., 4., 2., 3.], [6., 3., 2., 9.]]) + p*20 + q*2
            history = [0, 0] if q == 0 else branch['rounds'][-1]['outgoing_history']
            record = {'X': [*history, [5, 15, 30][p], [10, 5, 20][p]],
                      'ap_ids': [0, 1], 'episode_rewards': reward,
                      'outgoing_history': [max(history[0], reward.max()), reward.mean()]}
            branch['rounds'].append(record)
            return record

        def fit(rewards, options):
            return {'log_parameters': np.log([.2, rewards.mean(), 1.]), 'at_positive_floor': [False]*3}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'params.json'
            path.write_text(json.dumps(params))
            with patch.object(sr, '_make_branch', side_effect=make_branch) as branches, \
                 patch.object(sr, '_train_round', side_effect=round_) as training, \
                 patch.object(sr, 'fit_ou', side_effect=fit) as fits:
                result = sr.run_calibration(path, progress=False)['38']
                self.assertEqual(training.call_count, 6)
                self.assertEqual(branches.call_count, 3)
                self.assertEqual(fits.call_count, 12)
                self.assertEqual(result['X'].shape, (12, 4))
                for start in range(0, 12, 2):
                    np.testing.assert_array_equal(result['X'][start], result['X'][start+1])
                np.testing.assert_array_equal(result['Y'][:4, 3], [1., 6., 3., 8.])
                np.testing.assert_array_equal(result['X'][:4, :2], [[0, 0], [0, 0], [9, 3.75], [9, 3.75]])
                again = sr.run_calibration(path, progress=False)['38']
                self.assertEqual(training.call_count, 6)
                self.assertEqual(fits.call_count, 12)
                np.testing.assert_array_equal(again['Xi'], result['Xi'])
                params['calibration']['agent_config']['epsilon_decay'] = .003
                path.write_text(json.dumps(params))
                fresh = sr.run_calibration(path, progress=False)['38']
                self.assertNotEqual(fresh['signature'], result['signature'])
                self.assertEqual(training.call_count, 12)

    def test_failed_fit_keeps_training_and_does_not_average_or_train_twice(self):
        params = tiny_params()

        def train(branch, q):
            record = {'ap_ids': [0, 1], 'episode_rewards': np.ones((2, 4)), 'X': [0, 0, 5, 10]}
            branch['rounds'].append(record)
            return record

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(sr, '_make_branch', return_value={'rounds': []}), \
             patch.object(sr, '_train_round', side_effect=train) as trainer, \
             patch.object(sr, 'fit_ou', side_effect=RuntimeError('optimizer failure')):
            path = Path(temp) / 'params.json'
            path.write_text(json.dumps(params))
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, 'No sample was removed or perturbed'):
                    sr.run_calibration(path, progress=False)
            self.assertEqual(trainer.call_count, 1)

    def test_constant_round_is_reported_and_resume_preserves_all_training(self):
        params = tiny_params()

        def train(branch, q):
            p = branch['p']
            idle = np.zeros(4) if q == 0 else np.array([2., 4., 7., 3.])
            active = np.array([1+p, 4+2*p, 9+3*p, 2+p], float)
            rewards = np.stack([idle, active])
            history = [0, 0] if q == 0 else branch['rounds'][-1]['outgoing_history']
            record = {'X': [*history, 5., 5.], 'ap_ids': [0, 1],
                      'episode_rewards': rewards,
                      'outgoing_history': [max(history[0], rewards.max()), rewards.mean()]}
            branch['rounds'].append(record)
            return record

        def fit(rewards, options):
            if np.ptp(rewards) == 0:
                raise sr.ConstantRewardsError('constant')
            return {'log_parameters': np.log([.2, rewards.mean(), 1.]),
                    'at_positive_floor': [False]*3}

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(sr, '_make_branch', side_effect=lambda config, ch, p: {'p': p, 'rounds': []}), \
             patch.object(sr, '_train_round', side_effect=train) as training, \
             patch.object(sr, 'fit_ou', side_effect=fit) as fitting:
            path = Path(temp) / 'params.json'
            path.write_text(json.dumps(params))
            result = sr.run_calibration(path, progress=False)['38']
            self.assertEqual(training.call_count, 6)
            self.assertEqual(result['total_ap_rounds'], 12)
            self.assertEqual(len(result['excluded_rows']), 3)
            self.assertEqual(result['X'].shape, (9, 4))
            self.assertEqual(result['diagnostics']['rank'], 3)
            self.assertEqual(result['row_ids'].tolist()[:3], [[0, 0, 1], [0, 1, 0], [0, 1, 1]])
            # Idle AP still contributes to the round mean: 16 / 8 = 2, not 4.
            np.testing.assert_array_equal(result['X'][1, :2], [9., 2.])
            with Path(result['checkpoint_path']).open('rb') as f:
                checkpoint = pickle.load(f)
            first = checkpoint['branches'][0]['rounds'][0]
            np.testing.assert_array_equal(first['episode_rewards'][0], np.zeros(4))
            self.assertEqual(first['ou_exclusions'][0]['reason'], 'constant_episode_rewards')
            self.assertNotIn(0, first['ou_fits'])
            resumed = sr.run_calibration(path, progress=False)['38']
            self.assertEqual(training.call_count, 6)
            self.assertEqual(fitting.call_count, 12)
            np.testing.assert_array_equal(resumed['Xi'], result['Xi'])

    def test_all_constant_rounds_save_training_but_do_not_invent_xi(self):
        params = tiny_params()

        def train(branch, q):
            record = {'ap_ids': [0, 1], 'episode_rewards': np.zeros((2, 4)), 'X': [0, 0, 5, 5]}
            branch['rounds'].append(record)
            return record

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(sr, '_make_branch', side_effect=lambda *args: {'rounds': []}), \
             patch.object(sr, '_train_round', side_effect=train) as training:
            path = Path(temp) / 'params.json'
            path.write_text(json.dumps(params))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, 'Only 0 identifiable SR AP-round rows'):
                    sr.run_calibration(path, progress=False)
            self.assertEqual(training.call_count, 6)
            self.assertEqual(len(list(Path(temp).rglob('Xi.csv'))), 0)

    def test_config_sample_count_and_notebook_compilation(self):
        params = sr.load_parameters(PARAMETERS)
        self.assertEqual(sr.validate_parameters(params), list(params['channel_freqs']))
        self.assertEqual(params['calibration']['agent_config']['architecture'], 'DQA')
        self.assertEqual(params['calibration']['Q'] // params['calibration']['episode_length'], 10)
        for key, value in [('Q', 50), ('Q', 1001), ('channels', ['not-a-channel'])]:
            bad = deepcopy(params)
            bad['calibration'][key] = value
            with self.assertRaises(ValueError):
                sr.validate_parameters(bad)
        params['radio_backend'] = 'ns3'
        with self.assertRaisesRegex(ValueError, 'python'):
            sr.validate_parameters(params)
        notebook = json.loads((PARAMETERS.parent / 'SR.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<SR notebook>', 'exec')


if __name__ == '__main__':
    unittest.main()
