"""Calibration contracts, without packet execution, generation or learning."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cluster_environment import Cluster_Environment
from nodes import AP
from python_radio import configure_python_radio, radio_config_from_params
from simulation import simulate_collaboration


PARAMS = {'python_radio_model': 'ns3_matched', 'ns3': {
    'reference_loss_db': 46.75, 'path_loss_exponent': 2., 'noise_figure_db': 7.}}


class PythonRadioTests(unittest.TestCase):
    def environment(self):
        kwargs = dict(bandwidth=40, psd_noise=-174, shadowing_loss=0, breakpoint_dist=40)
        aps = [AP(0, np.array([0., 0.]), [[0., np.inf]], 5.19, tx_power=20, **kwargs),
               AP(1, np.array([10., 0.]), [[0., np.inf]], 5.795, tx_power=17, **kwargs)]
        stas = [SimpleNamespace(get_position=lambda t: np.array([t, 0.]))]
        return Cluster_Environment(stas, aps)

    def test_matched_loss_noise_and_ap_state_agree(self):
        env = self.environment()
        configure_python_radio(env.aps, PARAMS)
        noise = -174 + 10*np.log10(40e6) + 7
        before = np.random.get_state()
        for d in (0., .5, 1., 5., 25., 50.):
            expected = 20 - 46.75 - 20*np.log10(max(d, 1.)) - noise
            self.assertAlmostEqual(env._get_link_sinrs_db(d)[0,0], expected)
            for i, ap in enumerate(env.aps):
                self.assertAlmostEqual(env._get_link_sinrs_db(d)[i,0], ap.calculate_snr([d,0]))
        np.testing.assert_array_equal(before[1], np.random.get_state()[1])
        self.assertEqual(before[2:], np.random.get_state()[2:])

    def test_legacy_is_unchanged_and_can_be_restored(self):
        env = self.environment()
        legacy = env._get_link_sinrs_db(5.).copy()
        expected = 20 - 20*np.log10(np.array([5.,5.])+1e-6) - 20*np.log10(5.19e9/3e8)
        expected -= -174 + 10*np.log10(40e6)
        np.testing.assert_allclose(legacy[:,0], expected)
        configure_python_radio(env.aps, PARAMS)
        self.assertFalse(np.allclose(env._get_link_sinrs_db(5.), legacy))
        configure_python_radio(env.aps, {})
        np.testing.assert_array_equal(env._get_link_sinrs_db(5.), legacy)

    def test_metrics_keep_shannon_formula_and_load_sharing(self):
        env = self.environment()
        env.stas *= 2
        env.num_stas = 2
        env.connection_matrix = np.array([[1,0],[1,0]])
        configure_python_radio(env.aps, PARAMS)
        snr = env._get_link_sinrs_db(10.)[0,0]
        expected = 40*np.log2(1+10**(snr/10))
        np.testing.assert_allclose(env.get_theoretical_link_capacities(10.), [expected,expected])
        np.testing.assert_allclose(env.get_theoretical_throughputs(10.), [expected/2,expected/2])

    def test_invalid_configuration_is_rejected_without_partial_node_changes(self):
        env = self.environment()
        for field in PARAMS['ns3']:
            for invalid in (True, -1, np.inf, np.nan, None):
                params = deepcopy(PARAMS); params['ns3'][field] = invalid
                with self.subTest(field=field,value=invalid), self.assertRaises(ValueError):
                    configure_python_radio(env.aps, params)
                self.assertFalse(hasattr(env.aps[0], 'python_radio_config'))
        with self.assertRaises(ValueError):
            radio_config_from_params({'python_radio_model': 'invalid'})

    def test_training_initializes_environment_with_calibrated_nodes(self):
        env = self.environment()
        params = dict(PARAMS, controller_capacity=(2,2), beta=.1)
        key = (0,0,0)
        scenario = {'simulation_params':params, 'STAs': [], 'APs':env.aps,
            'subcontrollers_agents':{key:SimpleNamespace(MDP_class=(2,2))},
            'decision_times_dict':{0.:[key]}, 'Free_STAs':{},
            'Clusters':{0:{0:{0:([0,1],[0,1])}}}}
        controller = SimpleNamespace(MDP_class=(2,2), first_decision_time=0., upload_instant=1.,
            cumulative_rewards_history=[], local_environment=None)
        def initialize(update, stas, aps, *, device):
            self.assertEqual(device, 'cpu')
            self.assertEqual(aps[0].python_radio_config, PARAMS['ns3'])
            controller.local_environment = Cluster_Environment([], list(aps.values()))
        controller.initialize = initialize
        controller.interact = Mock()
        with patch('simulation.convert_subcontroller', return_value=controller), patch('simulation.QDBMS'):
            simulate_collaboration(scenario, raw=True, progress=False)
        controller.interact.assert_called_once_with(0.)
        self.assertFalse(hasattr(env.aps[0], 'python_radio_config'))


if __name__ == '__main__':
    unittest.main()
