# Predicted objective spaces

Open `objective_spaces.ipynb` with the project Python environment and run its
cells in order. Edit the adjacent `simulation_parameters.json` for this
experiment's complete setup:

- `experiment`: classes, scenario seed, Sobol and prediction seeds, sample count,
  triggering horizon, normalized threshold bounds, conversion factors, fixed CCA,
  and the `pareto_fronts` realization/plot settings.
- `rapsova`: WLAN geometry, activity, mobility, demands, radio and scenario duration.
- `spatial_reuse`: the SR WLAN setup, duration, channel, clock, aggregation
  frequency, and the calibration/agent settings required by its predictor.

The initial snapshot preserves the settings previously inherited from Experiment 1
and SR calibration: RAPSOVA uses 30 APs, alpha pair `(30, 10)` and a 2000-second
scenario; SR uses 10 APs, alpha pair `(5, 5)`, channel 38 and a 110-second scenario.
SR's calibration `Q`, channel and alpha pair are derived from its physical
settings, so those values have one editable source. The SR duration automatically
extends to `max(configured duration, (horizon + 1) * Q * sr_time_step)`.
For horizon 50, Q=1000 and a 0.01-second slot, generation therefore covers at
least 510 seconds. No manual duration adjustment is needed. Longer configured
durations are preserved; `scenario_setup.json` records the effective duration.

Rerun the controls cell and following cells after editing the JSON. Scenario
preparation rereads the physical settings, and evaluation rejects settings changed
since preparation. The **Save the scenario setup** cell writes `scenario_setup.json`
with each class's actual scenario path, effective parameters (including any capacity
increase), seed, evaluation cutoff and Xi donor. This output is a record of the
prepared scenarios; `simulation_parameters.json` remains the editable input.

The notebook reads Xi from
`../Experiment 5/calibration_results.json` for RAPSOVA `(3, 3)`, `(5, 3)`,
`(8, 3)`, and SR channel `38`. Exact calibrated matrices are used when available.
For a missing RAPSOVA class `(n, m)`, the notebook borrows the saved RAPSOVA Xi
minimizing the absolute difference in action-space cardinality `m**n`. Ties prefer
the smaller cardinality, then the smaller `(n, m)` pair. Missing SR matrices use
channel `38`. At least one RAPSOVA matrix and channel `38` must be available for
the default four classes; otherwise the loading cell explains what is missing.
The loading table identifies each donor and substitution. Borrowed matrices are
independent in-memory copies; the calibration registry is never changed, and
only originally calibrated entries can be donors. Rerunning the loading cell
picks up newly exported exact matrices.

The design uses 100 shared scrambled Sobol sequences of length `horizon + 1` in
`[0, 1]` (51 elements for horizon 50). `F_pred` converts them exactly once to
actual thresholds: `15*n*m*u` for RAPSOVA, `10*u` for SR. The factors live in
`experiment.threshold_scaling`. The receiving class determines `n*m`, even when
its matrix was borrowed from another class. Actual threshold sequences remain
available as `actual_threshold_sequences_by_class`. Each sequence now receives
10 independent Xi-reward realizations by default, set by
`experiment.pareto_fronts.realizations_per_sequence`. The WLAN scenario and Xi
remain fixed; reproducible seeds vary across sequences and realizations. There
is one `trange` bar per class counting realizations. No real training,
calibration or ns-3 run is involved.

Compatible scenario caches from the preceding diagnostics are reused. When a
cache is missing or incompatible, executing the preparation cell generates and
saves a scenario with the local JSON settings. There is no runtime dependency on
Experiment 1's notebook controls or the SR calibration JSON. SR retains on/off
activity and max-RSSI association. The registry has no parameter metadata, so
retain the physical settings used to calibrate its matrices.

The final cell displays four Pareto-front plots with **both objectives minimized**:
uplink overhead in bytes and **negative** learning performance. The original
positive metric values are retained in `realizations_by_class` with shape
`(sequences, realizations, 2)`. `measurements_by_class` and `measurement_tables`
contain the empirical mean metrics, keeping positive learning performance.

The definitions and grouping match Cosmic Octopi's `front_utils.py` and
`Pareto fronts/script.py`. After common min/max normalization, RTS scalarizes
each sequence's mean vector then maximizes across sequences. The expected front
averages, across sequences, each sequence's maximum radial length over its
realizations. This preserves the source's sequence-major grouping exactly.
No STR front is computed. There are 200 directions by default. Both curves share
the componentwise worst observed point plus 5% of the observed ranges as the
minimization reference; the unpadded empirical nadir is also saved.

The first realization of each Sobol sequence is grey, RTS is red, the expected
front is green, and the reference is a black X. Constant axes are handled without
division by zero. Identical realizations produce collapsed fronts without jitter.
The coverage table still identifies classes with no completed learning episodes.

`Results/random_pareto_fronts` contains per-class `.npz` checkpoints with all raw
metrics, seeds, sequences and scenario/Xi metadata. Runs resume missing samples
and reuse exact completed batches. Changes to the scenarios, Xi, threshold scales,
design or prediction code select a new cache. The plotting cell independently
reloads the front options, so adjusting curve resolution or reference padding
does not require collecting new realizations. PNG/SVG figures and
`pareto_fronts.json` store the final curves, reference points and sample-file paths.

Extreme OU transition coefficients are evaluated in log space where necessary,
without capping the rewards. If a realization still produces an unrepresentable
reward or objective, the batch records its numerical error and continues with
the remaining draws and classes. Failed slots stay `NaN`; no replacement seed or
zero-valued objective is inserted. `realization_failures_by_class` and the saved
checkpoint's `failures_json` list the zero-based indices, seeds and reasons.
The final summary reports valid/failed counts; reruns skip already recorded
failures. Configuration errors and manual interruption still propagate.

Means and fronts use only sequences with all requested draws finite, keeping
equal realization counts. Excluded sequences are identified in the plots and
saved front metadata. Such fronts describe the retained subset, so inspect the
failure count before interpreting them as the full distribution. A class with
no complete sequences produces an explanatory figure, not a fabricated front.
The evaluation cell refreshes prediction modules in an existing kernel, so it
can be rerun directly after this numerical fix.

The previous notebook outputs from before the threshold-conversion fix are kept
in `Results/objective_spaces_before_threshold_conversion.ipynb`. Rerun the updated
cells to replace the affected outputs with the corrected predictions. The version
before repeated-realization fronts is kept in
`Results/objective_spaces_before_random_fronts.ipynb`.
