"""Continuous-time mobility: field, graph, timing, and scenario integration."""

import itertools
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from mobility import GridMobility, HoldingTimeField
from nodes import STA
from scenario_generation import scenario_initialization, decision_times
from scenario_horizons import NetworkTimeline
from test_scenario_horizons import parameters
from utils import uniform_AP_placement


class MobilityTests(unittest.TestCase):
    def test_gaussian_field_matches_equation_and_smoothing_limits(self):
        points, values = [[0, 0], [10, 0]], [.2, .8]
        field = HoldingTimeField(points, values, 10)
        self.assertAlmostEqual(field.mean([0, 0]), (.2 + .8 * np.exp(-.5)) / (1 + np.exp(-.5)))
        self.assertAlmostEqual(field.mean([5, 0]), .5)
        self.assertAlmostEqual(HoldingTimeField(points, values, 1e6).mean([0, 0]), .5)
        self.assertAlmostEqual(HoldingTimeField(points, values, .001).mean([9, 1]), .8)

    def test_random_field_locations_and_marks_stay_in_range(self):
        field = HoldingTimeField.sample((2, 5, 3, 6), 1, 30, np.random.default_rng(15))
        self.assertEqual(field.points.shape, (30, 2))
        self.assertTrue(np.all((field.points >= [2, 3]) & (field.points <= [5, 6])))
        self.assertTrue(np.all((field.values > 0) & (field.values <= 1)))

    def test_legal_steps_boundaries_and_hold_time_mean(self):
        field = HoldingTimeField([[0, 0]], [.5], 1)
        model = GridMobility((.1, 1.1, .1, 1.1), .25, field, rng=np.random.default_rng(145))
        model.advance(3000)
        positions = np.array(list(model.trajectory.values()))
        differences = np.diff(positions, axis=0)
        self.assertTrue(np.all((positions >= .1) & (positions <= 1.1)))
        np.testing.assert_allclose(positions / .25, np.round(positions / .25))
        np.testing.assert_allclose(np.linalg.norm(differences, axis=1), .25)
        self.assertTrue(np.all(np.count_nonzero(differences, axis=1) == 1))
        self.assertAlmostEqual(np.diff(model.times).mean(), .5, delta=.025)

    def test_uniform_initial_vertices_and_neighbour_selection(self):
        field = HoldingTimeField([[0, 0]], [.5], 1)
        rng = np.random.default_rng(251)
        initial = np.zeros((3, 3), int)
        for _ in range(4500):
            model = GridMobility((0, 2, 0, 2), 1, field, rng=rng)
            initial[tuple(model.vertex)] += 1
        self.assertTrue(np.all(abs(initial - 500) < 100))
        model.advance(5000)
        positions = np.array(list(model.trajectory.values()))
        counts = dict.fromkeys([(0., 1.), (2., 1.), (1., 0.), (1., 2.)], 0)
        for previous, following in zip(positions[:-1], positions[1:]):
            if np.array_equal(previous, [1, 1]):
                counts[tuple(following)] += 1
        total = sum(counts.values())
        self.assertGreater(total, 1000)
        self.assertTrue(all(abs(count / total - .25) < .04 for count in counts.values()))

    def test_piecewise_constant_positions_and_pickle_replay(self):
        field = HoldingTimeField([[0, 0]], [.5], 1)
        sta = STA(0, 3, 10, (0, 2, 0, 2), [10], .01,
                  alpha_6=.5, mobility_field=field, trajectory_horizon=0)
        first_position = sta.get_position(3).copy()
        event = sta.next_mobility_time
        np.testing.assert_array_equal(sta.get_position(np.nextafter(event, -np.inf)), first_position)
        sta.ensure_position_at(event)
        self.assertAlmostEqual(np.linalg.norm(sta.get_position(event) - first_position), .5)
        restored = pickle.loads(pickle.dumps(sta))
        np.testing.assert_array_equal(restored.get_position(event), sta.get_position(event))
        self.assertEqual(sta.sojourn_period, 10)

    def test_generation_is_independent_of_position_query_grid(self):
        field = HoldingTimeField([[0, 0]], [.5], 1)
        first = GridMobility((0, 2, 0, 2), .5, field, rng=np.random.default_rng(80))
        second = GridMobility((0, 2, 0, 2), .5, field, rng=np.random.default_rng(80))
        first.advance(10)
        for t in np.linspace(0, 10, 101):
            second.advance(t)
        self.assertEqual(first.times, second.times)
        np.testing.assert_array_equal(list(first.trajectory.values()), list(second.trajectory.values()))

    def test_invalid_parameters_and_isolated_grids(self):
        field = HoldingTimeField([[0, 0]], [.5], 1)
        for value in [0, -1, np.nan, np.inf, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                GridMobility((0, 2, 0, 2), value, field)
            with self.subTest(value=value), self.assertRaises(ValueError):
                HoldingTimeField([[0, 0]], [.5], value)
        for region in [(.1, .2, .1, .2), (0, .1, 0, .1)]:
            with self.subTest(region=region), self.assertRaises(ValueError):
                GridMobility(region, 1, field)

    def test_generators_include_mobility_events_and_share_one_field(self):
        params = parameters()
        params.update(alpha_2=100, alpha_3=100, alpha_4=2, alpha_5=3, time_step=1)
        def draw(scale):
            return {100: 100., 2: .2, 3: .5}.get(scale, .07)
        with patch('numpy.random.exponential', side_effect=draw):
            timeline = NetworkTimeline(params, uniform_AP_placement)
            snapshots = list(itertools.islice(iter(timeline), 14))
        times = [t for t, _, _ in snapshots]
        self.assertIn(.27, times)
        for sta in timeline.stas:
            self.assertIs(sta._mobility.field, timeline.mobility_field)
        params['simulation_time_horizon'] = 1
        with patch('numpy.random.exponential', side_effect=draw):
            stas, aps = scenario_initialization(params)
        times, _, _, _, _ = decision_times(stas, aps, params)
        for sta in stas:
            self.assertIs(sta._mobility.field, stas[0]._mobility.field)
            for event in sta.trajectory:
                self.assertIn(event, times)


if __name__ == '__main__':
    unittest.main()
