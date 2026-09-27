"""Parity with the old toy's evaluation metric after correcting only SINR layout."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from cluster_environment import Cluster_Environment
from simulation_parameters import default_simulation_params
from toy_scenarios import fixed_mobile_cluster
from utils import matrix_representation


class RealCodeMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((Path(__file__).resolve().parents[1] / 'Real_code.ipynb').read_text(encoding='utf-8'))
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if 'def evaluate_mean_throughput(' in ''.join(cell['source']))
        # Keep the archived notebook untouched. Extract only its metric function,
        # and correct its one indexing line as explicitly requested by the user.
        old = '.reshape(num_stas, num_aps)'
        if source.count(old) != 1:
            raise AssertionError('Reference evaluator changed; review its SINR extraction')
        source = source.replace(old, '.reshape(num_aps, num_stas).T')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'evaluate_mean_throughput')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'Real_code.ipynb:metric', 'exec'), namespace)
        cls.reference = staticmethod(namespace['evaluate_mean_throughput'])

    def test_matches_corrected_notebook_for_all_associations_with_unequal_dimensions(self):
        for n, m in [(2, 3), (3, 2), (3, 3), (5, 3)]:
            env = Cluster_Environment([None] * n, [SimpleNamespace(bandwidth=20)] * m)
            radio = np.linspace(-10., 40., n*m).reshape(m, n)
            env._get_link_sinrs_db = Mock(return_value=radio)
            # Adapter for the old evaluator's no-time _get_state signature.
            reference_env = SimpleNamespace(num_stas=n, num_aps=m, aps=env.aps,
                                             _get_state=lambda: np.r_[radio.ravel(), np.ones(n), np.zeros(m)])
            for action in range(m**n):
                env.connection_matrix = matrix_representation(action, n, m)
                reference_env.connection_matrix = env.connection_matrix
                actual = env.get_theoretical_throughputs(0.)
                self.assertAlmostEqual(actual.mean(), self.reference(reference_env), places=12)

    def test_ap_load_division_and_unassociated_stations(self):
        env = Cluster_Environment([None] * 2, [SimpleNamespace(bandwidth=20)] * 2)
        env._get_link_sinrs_db = Mock(return_value=np.array([[0., 10.], [-10., 0.]]))
        env.connection_matrix = np.array([[1, 0], [1, 0]])
        np.testing.assert_allclose(env.get_theoretical_throughputs(0.), [10., 10.*np.log2(11.)])
        env.connection_matrix = np.eye(2, dtype=int)
        np.testing.assert_allclose(env.get_theoretical_throughputs(0.), [20., 20.])
        env.connection_matrix = np.array([[0, 1], [0, 0]])
        np.testing.assert_allclose(env.get_theoretical_throughputs(0.), [20.*np.log2(1.1), 0.])
        env.connection_matrix[:] = 0
        with np.errstate(all='raise'):
            np.testing.assert_array_equal(env.get_theoretical_throughputs(0.), [0., 0.])

    def test_measurement_preserves_demand_rng_and_is_independent_of_beta(self):
        np.random.seed(31)
        env, _ = fixed_mobile_cluster(default_simulation_params(), 4, num_stas=2, num_aps=2)
        env.set_action(0, 0.)
        for sta in env.stas:
            sta.get_data_rate = Mock(side_effect=AssertionError('Throughput must not draw demands'))
        before = np.random.get_state()
        actual = env.get_theoretical_throughputs(0.)
        env.beta = 100.
        np.testing.assert_array_equal(env.get_theoretical_throughputs(0.), actual)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])


if __name__ == '__main__':
    unittest.main()
