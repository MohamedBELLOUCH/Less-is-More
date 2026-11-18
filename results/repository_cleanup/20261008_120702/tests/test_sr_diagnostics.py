"""CCA diagnostics must separate physical equivalence from similar mean rewards."""

import copy
import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from simulation_parameters import default_simulation_params
from spatial_reuse_dqn.diagnostics import diagnose_cca_actions
from spatial_reuse_dqn.slot_environment import (
    SRToyScenario, SpatialReuseEnvironment, generate_sr_scenario,
)


def _two_cells(slots=4):
    """CCA can serialize or reuse two saturated, high-quality downlinks."""
    power = np.full((slots, 4, 4), 1e-10)
    power[:, :2, :2] = power[:, 2:, 2:] = 1e-7
    for matrix in power:
        np.fill_diagonal(matrix, 0.)
        matrix[0, 2] = matrix[2, 0] = 1e-3
        matrix[1, 3] = matrix[3, 1] = 1e-3
    return SRToyScenario(
        params={}, aps=[SimpleNamespace(ap_id=i) for i in range(2)],
        stas=[SimpleNamespace(sta_id=i) for i in range(2)], mobility_field=None,
        time_step=.01, bandwidth_mhz=20., noise_mw=1e-9,
        received_power_mw=power,
        associations=np.tile([0, 1], (slots, 1)),
        demands_mbps=np.full((slots, 2), 1000.),
        priorities=np.tile(np.arange(4), (slots, 1)),
        receiver_draws=np.zeros((slots, 2)),
    )


class SRDiagnosticsTests(unittest.TestCase):
    def test_original_notebook_grid_has_one_behavior_on_the_actual_toy_trace(self):
        scenario = generate_sr_scenario(default_simulation_params(), 50, seed=0, progress=False)
        before = pickle.dumps(scenario)
        rng_before = pickle.dumps((np.random.get_state(), random.getstate()))
        thresholds = np.linspace(-82., -70., 10)
        diagnostic = diagnose_cca_actions(scenario, thresholds, num_slots=50)
        self.assertEqual(pickle.dumps(scenario), before)
        self.assertEqual(pickle.dumps((np.random.get_state(), random.getstate())), rng_before)
        self.assertEqual(diagnostic['num_slots'], 50)
        self.assertTrue(diagnostic['all_actions_equivalent'])
        self.assertEqual(diagnostic['distinct_behaviors'], 1)
        self.assertGreater(diagnostic['foreign_power_dbm_percentiles']['p0'], max(thresholds))
        self.assertEqual(len(diagnostic['rows']), len(thresholds))
        self.assertEqual({row['behavior_group'] for row in diagnostic['rows']}, {1})
        self.assertEqual(len({row['network_throughput_mbps'] for row in diagnostic['rows']}), 1)

    def test_controlled_thresholds_change_access_and_delivered_bits(self):
        scenario = _two_cells()
        diagnostic = diagnose_cca_actions(scenario, [-90., -82., -62., -52.],
                                          num_slots=4, downlink_fraction=1.)
        self.assertFalse(diagnostic['all_actions_equivalent'])
        self.assertEqual(diagnostic['distinct_behaviors'], 2)
        self.assertEqual([row['behavior_group'] for row in diagnostic['rows']], [1, 1, 2, 2])
        self.assertEqual([row['mean_active_transmitters'] for row in diagnostic['rows']], [1., 1., 2., 2.])
        np.testing.assert_allclose([row['network_throughput_mbps'] for row in diagnostic['rows']],
                                   [86.7, 86.7, 173.4, 173.4])
        self.assertEqual(diagnostic['foreign_power_dbm_percentiles'],
                         {'p0': -100., 'p50': -85., 'p100': -70.})
        # Every reported mean equals independently served bits; queues retain
        # all traffic not delivered, rather than creating an artificial gain.
        for row in diagnostic['rows']:
            env = SpatialReuseEnvironment(scenario, initial_cca_dbm=row['cca_dbm'],
                                          downlink_fraction=1.)
            measured = env.advance(4)
            unit = 1e6 * scenario.time_step
            served = measured['sta_throughputs_mbps'].sum(axis=0) * unit
            offered = scenario.demands_mbps.sum(axis=0) * unit
            np.testing.assert_allclose(served + env.queued_bits.sum(axis=0), offered)
            self.assertAlmostEqual(row['network_throughput_mbps'], served.sum() / (4 * unit))

    def test_grouping_requires_both_full_access_masks_and_full_device_throughputs(self):
        first = {
            'active_transmitters': np.array([[True, False, False, False],
                                            [False, True, False, False]]),
            'device_throughputs_mbps': np.array([[3., 0., 0., 0.], [0., 3., 0., 0.]]),
            'network_throughputs_mbps': np.array([3., 3.]),
        }
        different_access = {key: value[::-1].copy() for key, value in first.items()}
        different_service = copy.deepcopy(first)
        different_service['device_throughputs_mbps'][0, 0] = 2.
        different_service['device_throughputs_mbps'][1, 1] = 4.
        different_service['network_throughputs_mbps'] = np.array([2., 4.])
        with patch.object(SpatialReuseEnvironment, 'advance',
                          side_effect=[first, different_access, different_service, copy.deepcopy(first)]):
            diagnostic = diagnose_cca_actions(_two_cells(), [-82., -72., -62., -52.], num_slots=2)
        self.assertEqual([row['network_throughput_mbps'] for row in diagnostic['rows']], [3.] * 4)
        self.assertEqual([row['mean_active_transmitters'] for row in diagnostic['rows']], [1.] * 4)
        self.assertEqual([row['behavior_group'] for row in diagnostic['rows']], [1, 2, 3, 1])
        self.assertEqual(diagnostic['distinct_behaviors'], 3)

    def test_every_candidate_has_independent_empty_state_and_shared_read_only_trace(self):
        scenario = _two_cells()
        seen = []
        advance = SpatialReuseEnvironment.advance

        def record_initial_state(environment, count):
            self.assertIs(environment.scenario, scenario)
            self.assertEqual(environment.cursor, 0)
            np.testing.assert_array_equal(environment.queued_bits, 0.)
            np.testing.assert_array_equal(environment.histories, 0.)
            self.assertEqual(environment.history_length, 3)
            seen.append(environment)
            return advance(environment, count)

        before = pickle.dumps(scenario)
        with patch.object(SpatialReuseEnvironment, 'advance', record_initial_state):
            diagnose_cca_actions(scenario, [-90., -62.], num_slots=3,
                                 history_length=3, initial_cca_dbm=-100.)
        self.assertEqual(pickle.dumps(scenario), before)
        self.assertEqual(len(seen), 2)
        self.assertIsNot(seen[0], seen[1])
        for attribute in ('queued_bits', 'histories', 'thresholds_dbm'):
            self.assertFalse(np.shares_memory(getattr(seen[0], attribute), getattr(seen[1], attribute)))
        np.testing.assert_array_equal(seen[0].thresholds_dbm, -90.)
        np.testing.assert_array_equal(seen[1].thresholds_dbm, -62.)

    def test_foreign_power_excludes_own_cell_links_and_handles_absent_power(self):
        scenario = _two_cells()
        owners = np.r_[np.arange(2), scenario.associations[0]]
        scenario.received_power_mw[:, owners[:, None] != owners[None, :]] = 0.
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            diagnostic = diagnose_cca_actions(scenario, [-82., -62.], num_slots=2)
        self.assertFalse(emitted)
        self.assertEqual(diagnostic['foreign_power_dbm_percentiles'],
                         {'p0': -np.inf, 'p50': -np.inf, 'p100': -np.inf})
        one_cell = generate_sr_scenario(default_simulation_params(), 3, num_aps=1,
                                       num_stas=2, progress=False)
        diagnostic = diagnose_cca_actions(one_cell, [-82., -62.], num_slots=3)
        self.assertEqual(diagnostic['foreign_power_dbm_percentiles'],
                         {'p0': None, 'p50': None, 'p100': None})

    def test_invalid_inputs_fail_without_mutating_the_scenario(self):
        scenario = _two_cells()
        before = pickle.dumps(scenario)
        for slots in (0, -1, 5, True, 1.5, np.nan):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                diagnose_cca_actions(scenario, [-82.], num_slots=slots)
        for thresholds in ([], [-82., -82.], [[-82.]], [-np.inf], [np.nan], [-9.], ['bad']):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                diagnose_cca_actions(scenario, thresholds, num_slots=2)
        for options in ({'history_length': 0}, {'downlink_fraction': -1.},
                        {'downlink_fraction': 1.1}, {'initial_cca_dbm': np.nan},
                        {'initial_cca_dbm': True}, {'initial_cca_dbm': -9.}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                diagnose_cca_actions(scenario, [-82.], num_slots=2, **options)
        self.assertEqual(pickle.dumps(scenario), before)


if __name__ == '__main__':
    unittest.main()
