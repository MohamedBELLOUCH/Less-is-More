"""Exact OU predictions at float64 limits; no WLAN simulation or training."""
import unittest

import numpy as np

from model_calibration.prediction import simulate_rewards_from_xi


class PredictionNumericsTests(unittest.TestCase):
    def predict(self, parameters, episodes=3, paths=1):
        xi = np.zeros((4, 4))
        xi[0] = parameters
        return simulate_rewards_from_xi(xi, [1., 0., 0., 0.], episodes,
                                        n_paths=paths, seed=17)

    def test_reported_overflow_has_finite_exact_transition(self):
        logs = [783.1274835047074, 12.841837624876312, 273.0641484645666, 709020.1736197207]
        result = self.predict(logs)
        np.testing.assert_array_equal(result['paths'][0], [logs[3], np.exp(logs[1]), np.exp(logs[1])])
        np.testing.assert_array_equal(result['log_ou_parameters'], logs[:3])
        self.assertTrue(np.isinf(result['predicted_parameters'][0]))

    def test_single_episode_only_needs_initial_reward(self):
        result = self.predict([1000., 1000., 1000., 42.], episodes=1, paths=2)
        np.testing.assert_array_equal(result['paths'], [[42.], [42.]])

    def test_large_rate_and_volatility_can_give_finite_noise(self):
        # sigma=exp(800), rate=exp(1600), but sigma/sqrt(2*rate)=1/sqrt(2).
        result = self.predict([1600., np.log(100.), 800., 20.], paths=50000)
        self.assertAlmostEqual(result['paths'][:, 1].mean(), 100., delta=.01)
        self.assertAlmostEqual(result['paths'][:, 1].var(), .5, delta=.01)

    def test_underflow_rate_and_overflow_equilibrium_have_finite_drift(self):
        # rate*equilibrium=1; the exact unit-step transition rounds to r+1+noise.
        result = self.predict([-1000., 1000., np.log(2.), 20.], paths=50000)
        self.assertAlmostEqual(result['paths'][:, 1].mean(), 21., delta=.04)
        self.assertAlmostEqual(result['paths'][:, 1].var(), 4., delta=.08)

    def test_unrepresentable_transition_still_reports_numerical_failure(self):
        with self.assertRaises(FloatingPointError):
            self.predict([800., 1000., 2., 42.])

    def test_ordinary_seeded_paths_are_bitwise_unchanged(self):
        for rate in (.0001, .4, 1e6):
            logs = [np.log(rate), np.log(100.), np.log(2.), 60.]
            rate, equilibrium, volatility = np.exp(logs[:3])
            decay = float(np.exp(-rate))
            variance = .5/rate if rate > 350. else -.5*np.expm1(-2.*rate)/rate
            std = float(volatility*np.sqrt(variance))
            rng = np.random.default_rng(17)
            old = np.empty((20, 10)); old[:, 0] = 60.
            for episode in range(1, 10):
                old[:, episode] = (decay*old[:, episode-1] + (-np.expm1(-rate))*equilibrium
                                   + std*rng.standard_normal(20))
            np.testing.assert_array_equal(self.predict(logs, episodes=10, paths=20)['paths'], old)


if __name__ == '__main__':
    unittest.main()
