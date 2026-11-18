"""AP demand fairness uses observed rates and the frozen evaluation decisions."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from fixed_cluster import _evaluate_policy
from utils import matrix_representation


class APDemandFairnessTests(unittest.TestCase):
    def test_raw_demands_idle_aps_and_equal_weight_per_decision(self):
        # Uneven time intervals distinguish an arithmetic mean from time weighting.
        times = np.array([1., 1.01, 1.5])
        rates = np.array([[10., 30., 50.], [10., 30., 50.], [20., 20., 20.]])
        actions = iter([21, 0, 21])  # One STA per AP; all on AP 0; one per AP.
        env = SimpleNamespace(num_stas=3, num_aps=3, beta=100.)
        env._get_state = Mock(side_effect=[np.r_[np.zeros(9), row, np.zeros(3)] for row in rates])
        env.get_theoretical_throughputs = Mock(return_value=np.ones(3))

        def step(action, t):
            env.connection_matrix = matrix_representation(action, 3, 3)
            return 0.

        env.step = Mock(side_effect=step)
        result = _evaluate_policy(env, times, lambda state, t: next(actions),
                                  seed=42, device=torch.device('cpu'), end_time=2.,
                                  name='Test', progress=False)
        expected_loads = [[10., 30., 50.], [90., 0., 0.], [20., 20., 20.]]
        expected_indices = np.array([27./35., 1./3., 1.])
        np.testing.assert_array_equal(result['evaluation_required_rates_mbps'], rates)
        np.testing.assert_array_equal(result['evaluation_ap_demands_mbps'], expected_loads)
        np.testing.assert_allclose(result['evaluation_jain_indices'], expected_indices)
        self.assertEqual(result['mean_jain_index'], expected_indices.mean())
        self.assertEqual(result['jain_index'], 1.)
        self.assertNotAlmostEqual(result['mean_jain_index'],
                                  np.average(expected_indices, weights=np.diff(np.r_[times, 2.])))
        mean_loads = np.mean(expected_loads, axis=0)
        self.assertNotAlmostEqual(result['mean_jain_index'],
                                  mean_loads.sum()**2 / (3 * np.square(mean_loads).sum()))
        # Only the existing policy observation is needed; no additional state draws.
        self.assertEqual(env._get_state.call_count, len(times))
        self.assertEqual(env.step.call_count, len(times))

    def test_zero_demand_and_single_ap(self):
        for num_aps, rates in [(3, [0., 0.]), (1, [10., 50.])]:
            with self.subTest(num_aps=num_aps, rates=rates):
                env = SimpleNamespace(num_stas=2, num_aps=num_aps,
                                      connection_matrix=matrix_representation(0, 2, num_aps),
                                      step=Mock(return_value=0.),
                                      get_theoretical_throughputs=Mock(return_value=np.zeros(2)),
                                      _get_state=Mock(return_value=np.r_[np.zeros(2*num_aps),
                                                                        rates, np.zeros(num_aps)]))
                with np.errstate(all='raise'):
                    result = _evaluate_policy(env, np.array([0.]), lambda state, t: 0,
                                              seed=42, device=torch.device('cpu'), end_time=0.,
                                              name='Test', progress=False)
                self.assertEqual(result['mean_jain_index'], 1.)
                self.assertEqual(result['jain_index'], 1.)


if __name__ == '__main__':
    unittest.main()
