# Experiment 6: model-based optimization

Run `Model_based_heuristic.ipynb` from the top. The notebook has been prepared without execution.
The old synthetic demos are retained in `Results/Archive/Model_based_heuristic_before_paper.ipynb`.

The first code cell controls TEST (False by default), scenario count, Predict repetitions per candidate/scenario,
optimizer repetitions, optimization steps, reference Sobol tuples, duration, AP_PROP and seed.
Defaults are 20 scenarios, 20 prediction repetitions, 20 independent optimizer runs and
20 optimization steps. The main experimental section specifies 20 steps; the appendix says
10. This notebook follows the main section, with an editable step count.

Physical settings are read from this experiment's `simulation_parameters.json`. They follow
the approved Experiment 5 setup: alpha_4=5 s, alpha_5=40 s and duration 2000 s. Later edits
to Experiment 5 do not silently change Experiment 6. The four cases set `(alpha_1, alpha_7)`
to `(0.1, 0.1)`, `(0.1, 10)`, `(10, 0.1)` and `(10, 10)`.
The existing radio model, shared learning-performance definition and architecture rules remain in use.

## Prerequisites

In normal mode, first run `Experiment 5/Calibrate_all_MDP_classes.ipynb` to export
`Experiment 5/Calibration matrices/Xi_by_class.json` and `Sigma_by_class.json`.
Every configured RAPSOVA class and SR channel must have its own fitted matrices.
The notebook checks these files before generation and never substitutes a missing matrix.
Xi/Sigma paths are editable in its first cell. Calibrated residual covariance is used in normal-mode Predict.

With `TEST=True`, load `Experiment 5/TEST_Xi_matrices.json` instead. Calibrated Xi/Sigma exports
are not required, and no residual covariance is passed to Predict. Intrinsic OU realizations
remain stochastic. Existing physical TEST reward bounds prevent divergent forecasts; their
application is recorded in each candidate cache under `prediction_reward_limits`. Both modes
use the same optimization algorithms, learning-performance metric and figures. Optimization
dependencies below remain required in TEST mode.

Install the optimization dependencies in the notebook's environment from the project root:

```powershell
python -m pip install -e ".[optimization]"
```

## Experiment protocol

- Each case generates a fixed-duration ensemble. Methods share its scenarios and reward seeds
  within each repetition; different repetitions use independent reward seeds.
- All configured MDP classes participate. Generated AP channels are retained, and AP_PROP samples
  SR clients independently per channel. Only SR overhead is divided by AP_PROP; it is zero at AP_PROP=0.
- Equation 59 gives `J_k = max(1, ceil(mean triggering count))`. Optimization uses a unit box;
  thresholds are converted to `[0,60*n*m]` for RAPSOVA or `[0,10]` for SR. After J_k,
  the class maximum is applied for the remainder of the duration. Prediction does not stop at J_k.
- The minimization objective is `(total overhead, negative pooled mean learning performance)`.
  The shared learning metric remains the positive-exponent mean. All Predict realizations are
  averaged before scalarization. Failed realizations stop the run; none are dropped or replaced by zero.
- MORBO, qNParEGO and NSGA-II optimize full threshold sequences and, separately, one repeated
  threshold per class. Always upload bypasses upload gates, equivalent to negative-infinity
  thresholds. RAPSOVA replaces global quality at each batch with its best concurrent candidate;
  SR retains optimizer eligibility checks and FedAvg aggregation.
- All algorithms start with 16 Sobol points and use one new candidate per step. NSGA-II uses
  a population of 16, one offspring per step, SBX (probability 0.9, eta 15), polynomial mutation
  (eta 20), and duplicate elimination. MORBO restart-center evaluations are included in the
  cumulative evaluation count. No curves are smoothed or forced to improve.
- Report Equation 61's RTS hypervolume using Equation 60's 20 positive unit directions,
  in the original objective units. Pareto reporting uses the accumulated nondominated archive.
  The optimizer's internal regular hypervolume is not substituted for RTS.
- One reference is frozen before optimization: 1.1 times the maximum observed overhead and
  positive learning score. Compatible all-class Experiment 5 Sobol measurements are reused.
  A four-class-only result cannot provide this all-class reference. If necessary, an independent
  all-class Sobol batch is generated and cached before optimization. TEST always uses its own
  Predict reference batch, separately from measured results. N_REFERENCE_TUPLES controls
  this batch; its scenario/repetition counts use the top-cell controls.

MORBO uses the project's pinned official implementation. Equation 60's finite direction set is
also used for its restart scalarizations and qNParEGO's candidate weights. For qNParEGO the
directions are rescaled to simplex weights without changing their orientation. This follows
the main experimental section's discretization rather than the appendix's continuous weights.
qNParEGO retains augmented Chebyshev scalarization and qNEI. NSGA-II uses the
[pymoo implementation](https://pymoo.org/algorithms/moo/nsga2.html).

## Results and figures

Completed optimizer runs, raw objective realizations, full candidate archives, seeds and the setup
snapshot are cached under `Results/model_based/{TEST|normal}/<setup-id>`. Interrupted work reuses complete optimizer runs
and cached candidate evaluations. An interrupted optimizer restarts with the same seed; evaluated
candidates are loaded from cache. Each case is processed separately to limit memory usage.
Only the latest scenario remains in `Scenario`; the current ensemble stays in memory.

`figure_6_1` to `figure_6_4` compare optimizers on full sequences. `figure_6_5` to `figure_6_8`
compare constant-threshold searches and always upload. `figure_6_9` and `figure_6_10` combine
their four respective panels horizontally. Each has a data dictionary saved as a pickle and
an editable plotting cell that saves a tightly cropped PDF in this folder. Means and 95% t
confidence intervals are across optimizer repetitions. Step zero is the initial population.

Square panels use the existing serif style, colors, clean axes and frameless legends. Combined
figures use a 20.8 by 5.3 inch canvas, shared y scale, one horizontal legend above, and (a)-(d)
alpha-pair labels below. Tight exports include the raised legend and bottom labels.
Plotting uses the completed run's settings without checking changing source files.
