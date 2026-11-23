"""Multi-class Xi objective using the calibrated diagnostic replay engines.

The physical scenario is fixed. Preparing this object never trains or calibrates;
per-class prefixes and the shared exogenous SR trace are reused across BO calls.
"""

import ast
from collections.abc import Mapping
from copy import copy, deepcopy
import hashlib
from numbers import Integral, Real

import numpy as np

from experiment_analysis.horizon_selection import count_triggering_events
from experiment_analysis.single_class import scenario_through_class_horizon
from experiment_analysis.transfer_learning import _seeded
from . import diagnostic, results_registry, sr_diagnostic
from experiment_pipeline import Predict
from experiment_analysis.learning_performance import combine_learning_performance
from scenario_duration import simulation_prefix, scenario_duration, resolve_simulation_duration


def _key(key):
    if isinstance(key, str) and key.startswith('('):
        try:
            key = ast.literal_eval(key)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f'Invalid MDP class index: {key!r}') from exc
    return results_registry.class_key(key)


def _indexed(values, name):
    if not isinstance(values, Mapping):
        raise ValueError(f'{name} must be a dictionary keyed by MDP class indices')
    normalized = {}
    for key, value in values.items():
        canonical = _key(key)
        if canonical in normalized:
            raise ValueError(f'Duplicate aliases for class {canonical} in {name}')
        normalized[canonical] = value
    return normalized


def integer_horizons(horizons):
    """Accept exact integral medians only; fractional medians need a user choice."""
    normalized = _indexed(horizons, 'horizon_medians')
    for key, value in normalized.items():
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0 or value != int(value)):
            raise ValueError(f'Horizon for {key} must be a nonnegative integer. '
                             'Use an odd number of seeds or explicitly resolve fractional medians.')
    return {key: int(value) for key, value in normalized.items()}


class SurrogateObjective:
    """Return (total uploaded bytes, pooled mean learning performance).

    A class stops at min(sequence length, available triggering events), without
    an H+1 event or a threshold fallback. Sequences are literal thresholds in
    [0, 1], with no rescaling. Matrix keys accept native or registry JSON indices.

    Xi models generate rewards; they do not predict STA-to-AP actions or CCA
    actions. SR's empty-BSS mask therefore retains the calibration diagnostic's
    max-RSSI approximation over the complete original network. Class surrogate
    predictions contribute summed upload bytes and pooled mean performance.
    Treat the input scenario as immutable for the lifetime of this object.
    """

    def __init__(self, scenario, horizons, sr_parameters, *, seed=2042, simulation_duration=None):
        if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
                or not 0 <= seed < 2**32):
            raise ValueError('Surrogate seed must be an integer in [0, 2**32)')
        if scenario['simulation_params'].get('radio_backend', 'python') != 'python':
            raise ValueError('F_surrogate uses the Python diagnostic schedules')
        scenario = simulation_prefix(scenario, simulation_duration)
        self.scenario, self.seed = scenario, int(seed)
        self.simulation_duration = scenario.get('simulation_duration', scenario_duration(scenario))
        self.horizons = integer_horizons(horizons)
        counts = count_triggering_events(scenario)
        self.classes = {_key(key): key for key in counts}
        if set(self.horizons) != set(self.classes):
            raise ValueError('horizon_medians must contain exactly every configured RAPSOVA and SR class')
        self.used_events = {key: min(self.horizons[key], counts[native])
                            for key, native in self.classes.items()}
        self.sr_parameters = deepcopy(sr_parameters)
        self._prepared = False
        self.prefixes, self.traces = {}, {}
        self.last_metrics_by_class = {}
        self._duration_views = {}

    def for_duration(self, simulation_duration=None):
        """Reuse preparation for a time limit without shortening the original predictor."""
        if simulation_duration is None:
            return self
        end = resolve_simulation_duration(simulation_duration, self.simulation_duration)
        if end == self.simulation_duration:
            return self
        if end not in self._duration_views:
            result = copy(self)
            result.scenario = simulation_prefix(self.scenario, end)
            result.simulation_duration = end
            counts = count_triggering_events(result.scenario)
            result.used_events = {key: min(self.horizons[key], counts[native])
                                  for key, native in self.classes.items()}
            result._prepared = False
            result.prefixes, result.traces, result._duration_views = {}, {}, {}
            result.last_metrics_by_class = {}
            self._duration_views[end] = result
        return self._duration_views[end]

    def _seed(self, key):
        # Stable class streams: changing another class or a threshold does not
        # change this class's random innovations (common random numbers for BO).
        code = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')
        return int(np.random.SeedSequence([self.seed, code]).generate_state(1)[0])

    def _inputs(self, threshold_sequences, Xi_matrices):
        sequences = _indexed(threshold_sequences, 'threshold_sequences')
        matrices = _indexed(Xi_matrices, 'Xi_matrices')
        if set(sequences) != set(self.classes):
            raise ValueError('threshold_sequences must contain exactly every configured RAPSOVA and SR class')
        checked = {}
        for key, sequence in sequences.items():
            values = np.asarray(sequence)
            if (values.ndim != 1 or values.dtype.kind not in 'iuf'
                    or len(values) != self.horizons[key] or not np.isfinite(values).all()
                    or np.any(values < 0) or np.any(values > 1)):
                raise ValueError(f'Threshold sequence for {key} must contain exactly '
                                 f'{self.horizons[key]} finite values in [0, 1]')
            checked[key] = tuple(float(value) for value in values[:self.used_events[key]])
        required = [key for key in self.classes if self.used_events[key] > 0]
        missing = [key for key in required if key not in matrices]
        if missing:
            raise ValueError('Missing calibrated Xi matrices for evaluated classes: '
                             + ', '.join(missing)
                             + '. Export these classes to Experiment 5/calibration_results.json; '
                             'no prediction has started.')
        validated = {}
        for key in required:
            matrix = np.asarray(matrices[key])
            if (matrix.shape != (4, 4) or matrix.dtype.kind not in 'iuf'
                    or not np.isfinite(matrix).all()):
                raise ValueError(f'Xi for {key} must be a finite numeric 4x4 matrix')
            validated[key] = matrix.astype(float, copy=True)
        return checked, validated

    def _prepare(self):
        source = self.scenario
        for key, native in self.classes.items():
            if isinstance(native, tuple) and self.used_events[key]:
                # Existing helper stops after H+1: pass count-1 for EXACTLY count.
                self.prefixes[key] = scenario_through_class_horizon(
                    source, native, self.used_events[key] - 1)[0]
        channels = [key for key, native in self.classes.items()
                    if not isinstance(native, tuple) and self.used_events[key]]
        if channels:
            params = source['simulation_params']
            calibration = self.sr_parameters['calibration']
            if (params['sr_upload_frequency'] != calibration['Q']
                    or params['sr_time_step'] != self.sr_parameters['sr_time_step']):
                raise ValueError('SR scenario Q and sr_time_step must match the SR calibration settings')
            for key in channels:
                native = self.classes[key]
                view = dict(source)
                settings = deepcopy(params)
                settings['seed'] = self.seed
                settings['calibration'] = deepcopy(calibration)
                settings['calibration']['channels'] = [native]
                settings['channel_freqs'] = {native: params['channel_freqs'][native]}
                view['simulation_params'] = settings
                view['sr_agents'] = {ap: meta for ap, meta in source['sr_agents'].items()
                                     if meta['mdp_class'] == native}
                view['sr_decision_times_dict'] = {
                    t: tuple(ap for ap in ids if ap in view['sr_agents'])
                    for t, ids in source['sr_decision_times_dict'].items()}
                view['APs'] = [ap for ap in source['APs'] if ap.ap_id in view['sr_agents']]
                self.prefixes[key] = sr_diagnostic.through_horizon(
                    view, native, self.used_events[key] - 1)[0]
                # Validate every view before building the (more costly) shared trace.
                sr_diagnostic._validate(self.prefixes[key], np.zeros(self.used_events[key]))
            longest = max(channels, key=self.used_events.get)
            times = sorted(self.prefixes[longest]['sr_decision_times_dict'])
            # Keep all APs during max-RSSI association; do not move STAs to an
            # isolated channel merely because its objective is evaluated separately.
            shared = sr_diagnostic.build_activity_trace(source, times, progress=False)
            for key in channels:
                view = self.prefixes[key]
                columns = [j for j, ap in enumerate(shared['ids']) if ap in view['sr_agents']]
                length = len(view['sr_decision_times_dict'])
                self.traces[key] = {
                    'channel': self.classes[key], 'source_id': id(view),
                    'times': shared['times'][:length].copy(),
                    'ids': [shared['ids'][j] for j in columns],
                    **{name: shared[name][:length, columns].copy()
                       for name in ('active', 'traffic', 'boundary_active')},
                }
        self._prepared = True

    def __call__(self, threshold_sequences, Xi_matrices, *, simulation_duration=None):
        return Predict(self, threshold_sequences, Xi_matrices, protocol='objective',
                       simulation_duration=simulation_duration)

    def _predict(self, threshold_sequences, Xi_matrices, *, simulation_duration=None):
        limited = self.for_duration(simulation_duration)
        if limited is not self:
            result = limited._predict(threshold_sequences, Xi_matrices)
            self.last_metrics_by_class = limited.last_metrics_by_class.copy()
            return result
        self.last_metrics_by_class = {}
        sequences, matrices = self._inputs(threshold_sequences, Xi_matrices)
        if not self._prepared:
            self._prepare()
        metrics, performance_records = {}, []
        for key, native in self.classes.items():
            if not self.used_events[key]:
                metrics[native] = (0, 0.)
                continue
            prefix, seed = self.prefixes[key], self._seed(key)
            if isinstance(native, tuple):
                params = deepcopy(prefix['simulation_params'])
                params['calibration'] = {'parameter_pairs': [[params['alpha_1'], params['alpha_7']]]}
                predicted = Predict(
                    prefix, {'target_class': native, 'Xi': matrices[key], 'parameters': params},
                    protocol='rapsova', threshold_sequence=sequences[key], seed=seed, progress=False, return_details=True)
            else:
                with _seeded(seed):
                    predicted = Predict(
                        prefix, matrices[key], sequences[key], trace=self.traces[key],
                        protocol='sr', seed=seed, progress=False, return_details=True)
            metrics[native] = predicted['metrics']
            performance_records.append(predicted['paper_metrics'])
        self.last_metrics_by_class = metrics
        return (sum(pair[0] for pair in metrics.values()),
                combine_learning_performance(performance_records)['learning_performance'])
