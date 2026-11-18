# Experiment 6

Open `Model_based_heuristic.ipynb` and run its first section, **scenario generation and horizon selection**.
Edit `simulation_parameters.json` to change WLAN parameters, duration, or `experiment.scenario_seeds`.
The generation cell rereads the JSON every time it runs.

Defaults: five seeds (42?46), 100 seconds per scenario, controller capacity (8, 3),
channels 38/46/151/159, SR slots of 0.01 s, Q=1000, Python backend and CPU.
The setup retains the project's AP activity, STA arrivals, mobility rectangles and class response times.

Every generated scenario is saved to `Scenario/seed_<seed>/<date-time>.pkl`.
The latest compatible file for each seed is reused; changed generation settings create a new file.
The cache contains the full scenario object, not just the count summary. Pickles are ignored by Git.
No scenario is generated until you run the notebook.

RAPSOVA horizons count distinct scheduled class upload instants, including rejected uploads.
Simultaneous controllers of the same class share one event. SR horizons count scheduled
aggregation rounds, including empty rounds, rather than AP-slot observations.
Every configured class is included; zero counts are retained in the median across seeds.
`horizon_medians` uses tuple keys for RAPSOVA and string channel keys for SR.
The horizon-summary cell saves counts, medians, parameters and scenario paths to `horizon_results.json`.
For an even number of seeds the exact median can be fractional; integer BO dimensions are not chosen yet.

This stage does not run training or Bayesian optimization.


## Objective function

The second section defines `F_surrogate(scenario, threshold_sequences, Xi_matrices)`.
It returns the sum of predicted uploaded bytes and the NEGATIVE sum of learning performance,
using the existing per-class Xi replay engines and paper metrics. Threshold arrays
contain literal values in [0, 1] and have lengths given by `horizon_medians`.
Each class stops at its sequence length (no extra event), or at its last available
trigger if the scenario is shorter. Zero-horizon classes contribute zero.
Fractional median lengths require an explicit choice; they are never silently rounded.

Matrices are read from `Experiment 5/calibration_results.json`. Missing matrices
for evaluated classes cause an explicit error before prediction. This does not start
calibration or borrow another class's matrix. SR agent settings come from its existing
calibration JSON; Q and slot duration must match the scenario. Matrix-only exports
cannot certify compatibility with the WLAN configuration.

The surrogate predicts rewards and upload histories, not learned actions. SR keeps the
calibration diagnostic's max-RSSI activity mask computed over all original APs before
splitting the trace by channel. Prepared schedules/traces are reused for repeated calls
on the same immutable scenario. Each class uses a stable random seed across comparisons.
An example loads an already recorded scenario and samples the required threshold arrays.


`expected_F_surrogate(scenarios, threshold_sequences, Xi_matrices)` computes the
component-wise arithmetic mean of `F_surrogate` across equally weighted scenarios.
It accepts a list, a seed-to-scenario mapping, or a streamed iterable of scenario
objects, and displays a tqdm bar. Empty inputs and failed evaluations raise errors;
zero metric values remain in the average. The notebook includes an example that
streams the previously saved scenarios from disk, using the same thresholds and Xi
matrices for all of them. No generation, training, or calibration is launched.


## MORBO

The MORBO section uses the pinned official implementation in `third_party/morbo`,
with current-BoTorch compatibility changes documented there. Optional dependencies
are defined by the project `optimization` extra; from the repository root, run
`python -m pip install -e ".[optimization]"` in the notebook's environment.
The adapter concatenates median-length sequences into a stable [0, 1]^D vector and
decodes candidate vectors back into complete class dictionaries, including empty
sequences. Both F_surrogate and expected_F_surrogate now return minimization pairs:
(overhead, negative learning performance). Existing calibration metrics keep their
original positive learning-performance convention. Both values are negated only at
MORBO's internal maximization interface.

Run just the MORBO section for a standalone synthetic test: eight initial Sobol
points, two trust regions, one candidate per step, and ten acquisition iterations.
The synthetic shifted-DTLZ2 test uses small example sequence lengths, needs no Xi
or WLAN scenario, and is explicitly labeled as synthetic. Its one hypervolume curve
includes initialization at step0 and ten subsequent steps. The reference is fixed;
values are computed from all evaluated points without smoothing. Flat intervals
are legitimate. The figure (PNG/SVG) and raw evaluation history are saved in
`Experiment 6/Results/MORBO_synthetic/`.

`optimize_threshold_sequences(scenarios, Xi_matrices)` connects MORBO to the actual
median-horizon domain and expected_F_surrogate. It accepts a reusable collection or
a factory such as `recorded_scenarios` (without parentheses), so every candidate uses
the same ensemble. `RUN_WLAN_MORBO=False` leaves this actual optimization disabled
until the user enables it. Its output includes the Pareto threshold dictionaries,
minimization outcomes and measured hypervolume history. Specify one reference point
when comparing different runs; otherwise it is selected from initialization and
frozen for that run. Missing Xi matrices are never fabricated or substituted.


## qNParEGO

The qNParEGO section solves the same minimization problem and median-horizon dictionary
domain as MORBO. It follows the original BoTorch recipe: independent objective GPs,
random augmented Chebyshev scalarizations and qNoisyExpectedImprovement, with sequential
greedy pending-candidate conditioning for batches. It is not silently replaced with
qLogNParEGO. A narrow filter suppresses only the generic LogNEI migration notice.

The standalone CPU test uses the same synthetic function, eight initial Sobol points,
seed42, threshold dimensions and fixed hypervolume reference as MORBO. Ten subsequent
acquisition iterations yield one actual hypervolume curve. PNG, SVG, the raw evaluation
archive and scalarization weights are saved to `Results/qNParEGO_synthetic/`.

`optimize_threshold_sequences_qnparego(scenarios, Xi_matrices)` connects to the existing
expected_F_surrogate and actual horizon_medians. It accepts a reusable collection or a
factory such as `recorded_scenarios` and returns Pareto threshold dictionaries, minimization
outcomes and hypervolume history. `RUN_WLAN_QNPAREGO=False` leaves the WLAN run disabled.
The same `optimization` extra supplies qNParEGO's BoTorch dependencies.
