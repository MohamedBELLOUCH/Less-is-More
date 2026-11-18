"""Xi reward environments shared by online bandits and held-out comparisons."""
from copy import copy, deepcopy

import numpy as np

from experiment_analysis.objective_space_settings import actual_threshold_sequence
from model_calibration import diagnostic, sr_diagnostic
from model_calibration.objective import SurrogateObjective
from model_calibration.morbo_runner import _cpu_rng
from .event_metrics import EventMetrics
from experiment_pipeline import Predict


def sr_parameters(params, options):
    result = deepcopy(params)
    result['seed'] = options['bandit_seed']
    sr = deepcopy(options['sr_options'])
    sr.pop('device', None)
    result['calibration'] = dict(sr, beta_1=1, beta_2=5,
        Q=params['sr_upload_frequency'], channels='all', cpu_threads=options['cpu_threads'],
        parameter_pairs=[[params['alpha_1'], params['alpha_7']]])
    return result


class XiEnvironment(SurrogateObjective):
    """Reuse the calibrated engines; normalized arms are scaled exactly once.

    The Xi approximation replays each class independently and retains the SR
    diagnostic's max-RSSI activity mask. It predicts communication/learning,
    not coupled association/CCA decisions or packet throughput.
    """
    def __init__(self, scenario, horizons, parameters, scaling, *, seed=2042, simulation_duration=None):
        super().__init__(scenario, horizons, parameters, seed=seed, simulation_duration=simulation_duration)
        self.scaling = scaling

    def _inputs(self, sequences, matrices):
        sequences, matrices = super()._inputs(sequences, matrices)
        return {k: tuple(actual_threshold_sequence(v, self.classes[k], self.scaling))
                for k, v in sequences.items()}, matrices

    def for_seed(self, seed):
        # Preparing class schedules/activity is deterministic and expensive;
        # share it across independent OU reward streams, never across scenarios.
        if not self._prepared:
            self._prepare()
        result = copy(self)
        result.seed = int(seed)
        result.last_metrics_by_class = {}
        result._duration_views = {}  # Time-prefix caches must use this reward stream's seed.
        return result

    def objective(self, sequences, matrices, *, simulation_duration=None):
        result = np.asarray(self(sequences, matrices, simulation_duration=simulation_duration), float) * [1., -1.]
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite Xi objective')
        return result

    def train_policy(self, policy, matrices, *, progress_bar=None, cpu_threads=1, simulation_duration=None):
        return Predict(self, policy, matrices, protocol='online_policy',
                       progress_bar=progress_bar, cpu_threads=cpu_threads, simulation_duration=simulation_duration)

    def _train_policy(self, policy, matrices, *, progress_bar=None, cpu_threads=1, simulation_duration=None):
        """Independent class replays, with callbacks deciding each actual upload.

        Since Xi class environments and bandit statistics are independent, classes
        can be processed sequentially. The caller merges their recorded events
        by scenario/time before constructing the joint evaluation checkpoints.
        """
        limited = self.for_duration(simulation_duration)
        if limited is not self:
            return limited._train_policy(policy, matrices, progress_bar=progress_bar, cpu_threads=cpu_threads)
        dummy = {native: np.zeros(self.horizons[key]) for key, native in self.classes.items()}
        sequences, checked = self._inputs(dummy, matrices)
        if not self._prepared:
            self._prepare()
        policy.begin_scenario()
        metrics, failures = EventMetrics(), []
        def select(key, time, rewards, weights):
            performance = metrics.before(key, time, rewards, weights)
            return policy.select(key, time, performance)
        def observed(key, time, accepted):
            overhead = metrics.after(key, accepted)
            policy.observe_upload(key, overhead)
            if progress_bar is not None:
                progress_bar.update(1)
        with _cpu_rng(self.seed, cpu_threads):
            for key, native in self.classes.items():
                if not self.used_events[key]:
                    continue
                prefix, seed = self.prefixes[key], self._seed(key)
                try:
                    with np.errstate(over='raise', invalid='raise', divide='raise'):
                        if isinstance(native, tuple):
                            params = deepcopy(prefix['simulation_params'])
                            params['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]]}
                            Predict(prefix,
                                {'target_class': native, 'Xi': checked[key], 'parameters': params},
                                protocol='rapsova', threshold_sequence=sequences[key], seed=seed, progress=False,
                                threshold_callback=select, upload_callback=observed)
                        else:
                            Predict(prefix, checked[key], sequences[key], protocol='sr',
                                trace=self.traces[key], seed=seed, progress=False,
                                threshold_callback=select, upload_callback=observed)
                except (FloatingPointError, OverflowError) as error:
                    failures.append({'class': native, 'seed': seed, 'error': str(error),
                                     'completed_events': len(metrics.times.get(native, []))})
                    # Keep only completed finite events. No artificial reward or
                    # replacement seed is supplied to the bandit.
                    policy.pending[native] = None
        return {'metrics': metrics.metrics, 'failures': failures,
                'simulation_duration': self.simulation_duration,
                'triggering_events': sum(self.used_events.values())}
