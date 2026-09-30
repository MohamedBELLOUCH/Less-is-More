"""Fixed-duration scheduling checks with dummy nodes and stubbed physical generation."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from scenario_duration import duration_parameters, validate_scenario_duration
from scenario_generation import generate_and_save_scenario
from simulation_parameters import default_simulation_params, joint_simulation_params
from threshold_sequences import ThresholdSchedule
from spatial_reuse_dqn.scheduling import SRThresholdSchedule


class DurationTests(unittest.TestCase):
    def test_defaults_and_old_parameters_use_100_seconds(self):
        for params in (default_simulation_params(), joint_simulation_params(),
                       {'mdp_horizons': {(2, 2): 1000000}, 'sr_mdp_horizons': {38: 1000000}}):
            before = copy.deepcopy(params)
            normalized = duration_parameters(params)
            self.assertEqual(normalized['simulation_time_horizon'], 100.)
            self.assertNotIn('mdp_horizons', normalized)
            self.assertNotIn('sr_mdp_horizons', normalized)
            self.assertEqual(params, before)
        self.assertEqual(validate_scenario_duration({'simulation_time_horizon': .55}), .55)
        for bad in (0, -1, True, np.inf, np.nan, '100'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_scenario_duration({'simulation_time_horizon': bad})

    def test_exact_off_grid_endpoint_without_waiting_for_class_or_round_counts(self):
        params = dict(controller_capacity=(3, 2), time_step=.2, simulation_time_horizon=.55,
                      sr_enabled=True, sr_time_step=.1, sr_upload_frequency=2,
                      channel_freqs={38: 5.19, 46: 5.23},
                      mdp_horizons={(2, 2): 10000, (3, 2): 10000}, sr_mdp_horizons={38: 999, 46: 999})
        aps = [SimpleNamespace(ap_id=i, central_freq=5.19, cluster_membership_history={},
                               activation_durations=[[0., 2.]], is_active=lambda t: True)
               for i in range(2)]
        stas = [SimpleNamespace(sta_id=i, arrival_time=0., sojourn_period=2.,
                                _mobility=None, is_active=lambda t: True) for i in range(2)]
        with patch('scenario_generation.field_from_params', return_value=None), \
                patch('scenario_generation.scenario_initialization', return_value=(stas, aps)), \
                patch('scenario_generation.partitioning_APs', return_value=[aps]), \
                patch('scenario_generation.partitioning_stas', return_value=[stas]), \
                patch('scenario_generation.update_closest_APs'), \
                patch('scenario_generation.Path.cwd') as cwd:
            result = generate_and_save_scenario(params, save=False)
        cwd.assert_not_called()
        self.assertEqual(result['stopping_time'], .55)
        self.assertEqual(max(result['decision_times_dict']), .55)
        self.assertEqual(result['generated_duration'], .55)
        self.assertEqual(result['stopping_reason'], 'duration_reached')
        self.assertEqual(result['mdp_observation_counts'], {(2, 2): 1, (3, 2): 0})
        self.assertEqual(result['sr_mdp_observation_counts'], {38: 2, 46: 2})
        self.assertEqual(len(result['sr_decision_times_dict']), 5)
        self.assertNotIn('mdp_horizons', result['simulation_params'])

    def test_sequence_lengths_are_independent_of_duration(self):
        params = dict(controller_capacity=(2, 2), simulation_time_horizon=100.,
                      channel_freqs={38: 5.19}, sr_time_step=.01, sr_upload_frequency=1000)
        for values in ([], [123.], [-5., 1., 99.]):
            rapsova = ThresholdSchedule({'simulation_params': params}, {(2, 2): values}, {(2, 2): 7.})
            sr = SRThresholdSchedule(params, {38: values}, {38: 7.})
            self.assertEqual([rapsova.next_threshold((2, 2)) for _ in range(len(values) + 1)], values + [7.])
            self.assertEqual([sr.next_threshold(38) for _ in range(len(values) + 1)], values + [7.])


if __name__ == '__main__':
    unittest.main()
