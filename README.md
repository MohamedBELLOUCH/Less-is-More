# RAPSOVA simulation workflow

Use `getting_back.ipynb` to specify parameters, call
`generate_and_save_scenario`, and compare the three supported strategies:

- **Strategy 2:** upload when the history-based reward quality exceeds the
  global quality by `n * m * threshold`; keep the highest-quality upload.
- **Raw collaboration:** upload every update and replace the global update
  unconditionally, in the existing shuffled controller order.
- **Max-RSSI:** associate with the AP having the highest received RSSI, without learning.

`getting_back.ipynb`, `RAPSOVA_toy_experiments.ipynb` and `Toy scenarios.ipynb` load a fresh dictionary from
`simulation_parameters.default_simulation_params()`. Edit `simulation_parameters.py`
to change defaults for both notebooks; notebook-local overrides affect only that
experiment. Existing alpha values, radio settings, and class horizons are preserved.

## Learning architectures

- `DQA_architecture.py`: `DQA`, `DQA_Agent`, `DQA_Subcontroller`. The original
  network concatenates state and flattened association matrix and returns scalar
  Q(s, a). Its two linear layers and parameter layout are preserved.
- `DQN_architecture.py`: `DQN`, `DQN_Agent`, `DQN_Subcontroller`. Vanilla DQN uses
  state -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(m**n). All action
  Q-values are unbounded outputs in the environment's existing action-index order.
- `AQL_architecture.py`: `AQL`, `AQL_Agent`, `AQL_Subcontroller`. Amortized Q-Learning
  combines a scalar state/action critic with a learned autoregressive categorical
  proposal over each STA's AP choice. Each choice conditions on the state and
  earlier choices. It scores sampled proposal and uniform actions instead of
  enumerating the action space; both networks are included in saved parameters.
  RAPSOVA subcontrollers upload both the Q-value network and proposal network
  together. The shared database stores both, and new subcontrollers download both.
- `rl_common.py`: replay buffer, parameter-copy helpers, epsilon-greedy selection,
  target-network Bellman update, batched learning, training loop, and subcontroller
  history/cooperation infrastructure shared by all architectures. Controllers expose their
  local learning agent as `controller.agent`.
- `architectures.py`: factories ensure databases, agents and controllers use
  matching model types. `DQLMultiMDP.py` is only a compatibility import module for
  old saved DQA scenarios/results and notebooks; it contains no implementation.

Vanilla DQN gathers Q(s, a) for sampled replay actions and uses
`reward + gamma * (1 - done) * max_a Q_target(next_state, a)` for its target.
It uses the existing Adam/MSE, replay size, target synchronization and epsilon
schedule. DQA keeps batched state/action enumeration. Agents default to CPU;
all three architectures also support CUDA through their `device` argument.

AQL is based on Van de Wiele, Warde-Farley, Mnih and Mnih (2020),
[Q-learning in enormous action spaces via amortized approximate maximization](https://arxiv.org/abs/2001.08116).
It caches sampled maximizing actions for current and next states when collecting
transitions, then reuses them during replay as in Algorithm 2. It trains the
proposal to increase their log probability with entropy regularization. Each maximization draws N proposal and
M uniform actions **with replacement**; duplicates are possible. N and M each
default to `ceil((m**n) / 6)` (365 each for 7 STAs and 3 APs). The current adaptation
uses the existing one-step Bellman targets, replay capacity, epsilon schedule and
target synchronization cadence. It does not reproduce the paper's full training
setup. AQL uses Adam at `2e-4`; entropy coefficient `0.01` is an adjustable local
choice. DQA/DQN retain their `1e-3` learning rates.

RAPSOVA's default is `simulation_params["architecture"] = "RAPSOVA"`. For each MDP
class `(n, m)`, it selects the architecture from action-space cardinality `m**n`:

| Action-space size | Architecture |
|---|---|
| `m**n <= zeta_small` | DQN |
| `zeta_small < m**n <= zeta_high` | DQA |
| `m**n > zeta_high` | AQL |

Shared parameters set `zeta_small = 27` and `zeta_high = 3**5` (243).
At capacity `(7, 3)`, DQN handles `(2,2), (2,3), (3,2), (3,3), (4,2)`;
DQA handles `(5,2), (4,3), (5,3), (6,2), (7,2)`; AQL handles `(6,3), (7,3)`.
`architectures.class_architectures` is the common selection rule used by both
scenario generators, the model database, and true/approximate collaboration.
Thresholds must be positive integers with `zeta_small <= zeta_high`.

Setting `architecture` to `"DQA"`, `"DQN"`, or `"AQL"` still forces a single
architecture for controlled comparisons. All Strategy 2 entry points and raw
collaboration wrappers accept this override. Stored explicit architecture settings
are honored; omitted settings now select RAPSOVA with the default cutoffs. A run
creates fresh models matching each class; weights are not transferred between
architectures. To replay an old single-architecture scenario with the new rule,
pass `architecture="RAPSOVA"`. For example, with true simulators:

```python
from baselines import simulate_strategy_2

rapsova = simulate_strategy_2(scenario, threshold_sequences, architecture="RAPSOVA")
dqa = simulate_strategy_2(scenario, threshold_sequences, architecture="DQA")
dqn = simulate_strategy_2(scenario, threshold_sequences, architecture="DQN")
aql = simulate_strategy_2(scenario, threshold_sequences, architecture="AQL")
```

## Class response intervals

For class `(n STAs, m APs)`, DQN, DQA and AQL all use the specified response
interval **`time_step + m**n / 4000` seconds**. Max-RSSI (including unmanaged
cluster fallback) responds every `time_step` on the global base grid.
With `time_step = 0.01`, a `(3,3)` class responds every 0.01675 seconds and a
`(7,3)` class every 0.55675 seconds. These are simulated decision intervals,
not measured CPU/GPU runtimes or a delay before applying an action.

`response_timing.py` provides the shared rule. Both generators retain every
physical event and base-grid instant, and insert off-grid policy responses
without rounding them to the base step. A membership change starts a fresh
controller with an immediate decision and a new response clock; this includes
STA replacements that leave the class size unchanged. The old controller never
acts at the successor's boundary. Associations persist between decisions, with
inactive links disconnected at the actual departure/shutdown time. Class
occurrence counts and their strict stopping condition remain unchanged.

Controller interaction counts, episode counts and final upload times follow
actual policy responses. Upload rules remain unchanged; short-lived controllers
may finish without a complete episode. `horizon`/`TRAINING_STEPS` still count
master events, now the union of physical/grid events and policy responses,
not an equal number of training updates per class. The existing progress bar
counts those master events. The same numeric budget can now reach a different
physical cutoff than an older scenario.

New scenarios carry `response_time_model = "action_space_v1"` and a
`response_intervals` table. Regenerate old saved scenarios and retrain to use
these clocks; the notebooks check this explicitly. Legacy pickles remain
replayable with their recorded schedules. Frozen-QDB network evaluation uses
only committed models and reports both `evaluation_times` (common metric
samples) and `inference_times`/`inference_history` (actual policy responses).
Throughput and within-cluster-then-network fairness are averaged equally across
the common grid, so slower policies do not change the sampling weights.

## RAPSOVA toy experiments with real training

`RAPSOVA_toy_experiments.ipynb` prepares a Strategy 2 run using the true simulator
in `baselines.py`, with per-class RAPSOVA architecture selection. Its configuration
table displays each class's action-space size and selected architecture. Shared defaults
now allow 7 STAs and 3 APs per subcontroller, with occurrence horizon 3 for each
of the 12 classes `(2..7, 2..3)`. Notebook-local class horizons are editable (the
current experiment uses 2). Each class gets a zero threshold sequence matching
its horizon, with zero fallback after exhaustion. Generation stops only after
every class's occurrence count is strictly greater than its assigned horizon.

Run the notebook's configuration, scenario-generation and training cells in order.
It reuses the shared physical models and true training loop, with notebook-aware
progress bars for generation and simulation. The notebook is supplied unexecuted.
`getting_back.ipynb` now derives its threshold dictionaries from the shared class
horizons, so it also supports the increased capacity; its existing approximate
mode and fallback threshold 20 remain available there.

The RAPSOVA notebook uses `TRAINING_STEPS = 10**5` to truncate Strategy 2 by
master-event count. `baselines.simulate_strategy_2(..., return_qdb=True)` returns
`(overhead, instability, transitions, STAs, APs, qdb)`; omission keeps the existing
five-result API. The diagnostics wrapper in `selection_strategies` appends QDB
to its usual eight results when requested. The QDB records the actual training
step count/time and contains only accepted uploads made by that cutoff. Local
models whose scheduled upload has not happened are not flushed into it.

`network_evaluation_window(scenario, TRAINING_STEPS, 10.0)` checks that the saved
scenario covers a complete continuation before training begins. Its start T is
the first unprocessed master event instant. Insufficient coverage raises an error;
choose fewer training steps or a longer scenario rather than extrapolating.
`evaluate_network_policies(scenario, qdb, initial_nodes=(STAs, APs), duration=10.0)`
then compares RAPSOVA and max-RSSI in [T, T+10). RAPSOVA acts on its saved
class clocks, while max-RSSI acts on the global `time_step` grid. Both methods
are measured on that same base grid and hold associations between responses.
Both methods start from separate copies of the training cutoff's node state and
use identical raw per-STA demand samples. RAPSOVA uses the saved cluster schedules
and fallback assignments, but loads fresh frozen inference agents exclusively
from QDB models, including both AQL networks. It performs no training, reward
sampling, replay insertion or QDB updates; epsilon exploration is disabled.

The notebook ends with two bar plots: mean throughput and Jain fairness across
the whole network. Throughput is averaged across all active STAs at each instant,
using the existing load-shared Shannon metric, then equally across common grid samples.
Fairness first computes Jain's index within each cluster across its active APs'
total associated raw STA demand, including idle APs. At each instant, these
cluster indices are averaged with equal weight per cluster, then the resulting
sampled means are averaged equally over the window. Both methods use the
same saved AP partition, recovered from the master-event-indexed AP membership
history; idle clusters and clusters without an RL subcontroller are included.
Inactive APs are excluded. Empty-STA instants have throughput zero. Zero-demand
clusters and single-AP clusters have Jain 1. With no active clusters, fairness is
undefined; these instants are excluded from its mean and the table reports the
defined-observation count. Each history row retains `cluster_jain_indices`, keyed
by the tuple of AP IDs in that cluster, and `jain_index` is their arithmetic mean.
Detailed time-series data,
associations, active-node IDs and demand samples are retained in `network_comparison`.
Classes without an accepted QDB upload use their initial model; `qdb_summary`
reports the stored training history so those classes are visible.

## Mobile fixed-cluster architecture comparison

Run `Toy scenarios.ipynb` from its first cell to compare DQA, DQN, AQL and Max-RSSI.
This explicit architecture comparison remains separate from RAPSOVA's per-class rule.
`N_STAs`, `N_APs`, `BETA`, `NUM_EPISODES`, `STEPS_PER_EPISODE`, `ARCHITECTURES`
and `INCLUDE_MAX_RSSI` are editable in its parameters cell. `AQL_N`, `AQL_M`, `AQL_ENTROPY`,
and `AQL_LEARNING_RATE` control AQL through `agent_options`; `None` for N or M
selects the ceiling of one sixth of the action space.

`fixed_mobile_cluster(..., evaluation_duration=10.0)` generates the training
transitions at the class response interval and then extends physical trajectories through
T + 10 seconds, where T is `decision_times[training_steps]`. It retains fixed
membership, uniform AP placement, and the shared physical model. Trajectories are
generated once before training so policy randomness cannot alter mobility.
The notebook retains 100 episodes of 100 interactions and exposes
`EVALUATION_DURATION = 10.0` in seconds, rather than a fixed inference step count.

`compare_architectures(..., evaluation_duration=10.0)` trains each model on a
separate copy with common seeds, then freezes it. At each class response in [T, T + 10),
it selects and applies an association with epsilon exploration disabled. The final
association is held through T + 10. No optimizer/target updates, replay insertion,
or epsilon decay occurs during this period. AQL retains sampled candidate search
using its frozen critic and proposal. Physical and demand realizations match across
methods; their association/load histories evolve independently.

With `include_max_rssi=True`, Max-RSSI uses base-step inference times and the existing
per-AP RSSI selector. In this fixed-cluster experiment, both clocks start at T.
Metrics for every policy are sampled at T + k*time_step, including between
learned responses, using the association currently held. Its independent radio RNG preserves common demand draws.
For a baseline-only run, pass the array of decision instants to
`evaluate_max_rssi(env, evaluation_times, end_time=T+10, seed=SEED)`.
Both generation and comparison default to zero evaluation duration for existing
single-snapshot callers; the notebook explicitly selects 10 seconds.

At each common measurement instant, theoretical mean throughput uses `Real_code.ipynb`'s
load-sharing metric with corrected STA-AP link indexing:
`mean(B * log2(1 + 10**(SNR_dB/10)) / associated_AP_load)` Mbps.
Each AP's load is its associated STA count after applying the decision; unassociated
STAs contribute zero. `Cluster_Environment.get_theoretical_throughputs(t)` supplies
these per-STA rates using the state's AP-by-STA radio layout. The notebook averages
the spatial means equally across common samples in the 10-second inference window,
matching the fairness aggregation. There is no duration weighting, demand cap or
reward smoothing in this metric. The common state radio
model uses the first AP's parameters for all links, without interference or
shadowing. Equal resource sharing is a theoretical estimate, without MAC overhead.
The original `Real_code.ipynb` remains unchanged as the reference.

Results retain `evaluation_times`, `evaluation_actions`, `evaluation_rewards`,
`evaluation_sta_throughputs_mbps` (samples by STAs), and
`evaluation_mean_throughputs_mbps` (one spatial mean per sample), plus
`evaluation_start_time` and `evaluation_end_time`. Scalar fields `evaluation_time`,
`evaluation_action`, `evaluation_reward`, `sta_throughputs_mbps`, and
`mean_throughput_mbps` describe the final decision only for existing callers.
`window_mean_throughput_mbps` is the arithmetic mean of all per-decision spatial
means, and `window_sta_throughputs_mbps` contains each STA's mean across decisions.
The notebook uses these window averages for its throughput tables and bar chart.
It also displays the throughput trace for the full period; association maps still
show the final decision.
`progress=True` shows separate training and inference progress bars.

The fairness bar chart reports the arithmetic mean of Jain's AP-demand index
over the same common measurement instants in [T, T + 10). At each instant,
`D_a = sum(required_rate_s for STAs associated with AP a)` and
`J = sum(D_a)**2 / (N_APs * sum(D_a**2))`. All APs, including idle APs with zero
demand, enter the index. Raw rates are shared across methods at every measurement, without
smoothing; the zero-total-demand case uses J=1 by convention.
`evaluation_required_rates_mbps`, `evaluation_ap_demands_mbps`, and
`evaluation_jain_indices` retain the per-decision measurements. `mean_jain_index`
averages the indices with equal weight per decision, and `jain_index` is the final
decision's value. This is not Jain's index of the time-averaged AP loads, and no
duration weighting is applied. Throughput and fairness bars use the same window
and equal weight per decision, excluding all training interactions.

The notebook's `DEVICE = "auto"` selects CUDA when available. Use `"cuda"` to
require a GPU or `"cpu"` for a CPU comparison. The parameters cell prints the
PyTorch build, selected device and GPU name. The comparison table records each
model's device and training/evaluation times; CUDA work is synchronized before
ending each timer. Per-model overrides are also possible, for example
`AGENT_OPTIONS["AQL"]["device"] = "cpu"`. Without an explicit device argument,
`compare_architectures` and standalone agents retain the CPU default.

The notebook exposes `AQL_DEVICE = None` to inherit `DEVICE`; set it to `"cpu"`
to force just AQL onto the CPU. `AQL_CUDA_GRAPHS = True` enables AQL's optimized
GPU path. It captures fixed-shape sampled search and forward/backward operations
with [CUDA graphs](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-graphs),
reducing Python and kernel-launch overhead. The autoregressive proposal, fresh
random draws, N/M budgets, replay transitions, Adam updates and target cadence
are unchanged. Capture warm-up does not update model weights or spend training
interactions. Set `AQL_CUDA_GRAPHS = False` to compare against ordinary CUDA
execution. CPU execution ignores this option. There is a one-time graph setup
cost per agent; saved agents rebuild their process-local graphs when used again.

Neural network evaluation/optimization, sampled replay minibatches and AQL
candidate sampling use the selected device. The NumPy mobility, radio/reward
simulation and replay storage run on CPU. GPU execution therefore does not
accelerate every part of an experiment. Small networks and frequent CPU/GPU
transfers can make CUDA slower; compare wall times for the workload being studied.
Identical seeds need not produce identical CPU and CUDA learning trajectories.
Model uploads still contain independent CPU tensors, including both AQL networks,
so the shared model database and exported weights remain portable.

For the project's Windows Python 3.14 environment, install the matching CUDA
build after the ordinary requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
```

This uses the [official PyTorch CUDA wheel index](https://download.pytorch.org/whl/cu126/torch/).
Restart the notebook kernel after replacing PyTorch, select the project's `.venv`,
and run the notebook from its imports cell. The new build is loaded only by a
fresh Python process.

Time and associations continue across training windows, with one initial reset.
All agents' `train` methods accept N+1 `decision_times` for N transitions.
DQA/DQN evaluation uses exact greedy actions; AQL retains stochastic proposal
and uniform sampling for approximate maximization, even with epsilon disabled.
The notebook overlays training/evaluation reward curves and reports mean
reward, reward variation, training wall time, candidate budgets and network
parameter counts (including both AQL critic and proposal).
It also shows each final association and the common trajectories. Evaluation
reward variability is not a confidence interval across independent experiments.
This single-scenario comparison is a diagnostic, not a convergence guarantee.
Access the models using `comparison[name]["agent"]` for `"DQA"`, `"DQN"`, or `"AQL"`.

The toy notebook exposes `BETA` in its parameters cell. This is passed to
`fixed_mobile_cluster(..., beta=BETA)` and stored in `env.beta`, so training and
evaluation share the same reward smoothing automatically. Rerun cluster
creation and training after changing it. The shared environment also accepts an
explicit per-call `step(..., beta=...)` override; omitted beta uses `env.beta`.
The old unconditional `beta = 0.1` inside the reward calculation has been removed.

For rate d, mean m and range r over the current STAs, the smoothed denominator is
`m + (d - m) * exp(-beta * r * abs(d - m))`. Beta must be finite and nonnegative:
zero preserves the original rates; increasing it shrinks deviations toward the
cluster mean. This smooths differences across STAs, not across time. For demands
[10, 30, 50] Mbps, beta=0.001 gives approximately [21.01, 30, 38.99], while beta=0.1
already gives essentially [30, 30, 30]. Equal required rates are unaffected;
with `data_rates=[10]`, adjusting beta cannot change the reward. Use heterogeneous
rate choices to investigate its effect, keeping other experimental settings fixed.

`baselines_approx.py` provides the reward-approximated comparisons;
`baselines.py` provides true simulations using the selected DQA, DQN, or AQL architecture.
Both use the common event loop in `simulation.py` and database in `qdb.py`.

```python
from baselines_approx import (
    simulate_strategy_2,
    simulate_raw_collaboration_scheme,
    simulate_max_RSSI_association,
)

# Each sequence must have exactly the horizon saved for that MDP class.
# Constant sequences are useful for comparison; edit each sequence independently.
threshold_sequences = {
    pair: [5] * horizon
    for pair, horizon in scenario["simulation_params"]["mdp_horizons"].items()
}
max_thresholds = {pair: 20 for pair in threshold_sequences}
strategy_2 = simulate_strategy_2(
    scenario, threshold_sequences, Xi=Xi, max_thresholds=max_thresholds
)
raw = simulate_raw_collaboration_scheme(scenario, Xi=Xi)
stas, aps = simulate_max_RSSI_association(scenario)
```

For true simulations, import from `baselines` and omit `Xi`. Raw collaboration
does not accept a threshold. Collaboration results are five-tuples:
`(upload_count, instability, transition_counts, STAs, APs)`.
`horizon=-1` (or `None`) processes all master event instants; a nonnegative
integer limits their count, not the number of updates performed by each model. Instability is `NaN` when no episode has completed.

The diagnostic entry points are retained: `selection_strategies.py` adds the
agents and per-class best/worst rewards to that five-tuple;
`selection_strategies_approx.py` adds normalized per-agent reward histories
(GSCRs) and per-class best/worst rewards instead.

## Threshold sequences

All four `simulate_strategy_2` entry points accept `threshold_sequences`, a
dictionary keyed by `(STA count, AP count)`, instead of a scalar threshold.
Every class within `controller_capacity` must be present, with a one-dimensional
sequence of exactly `simulation_params["mdp_horizons"][pair]` entries.
Values must be **finite real numbers**, without lower or upper bounds. Lists, tuples, and one-dimensional
NumPy arrays are supported. Invalid dictionaries fail before simulation begins.

At the first triggering instant for a class, its agents use the first sequence
entry; at the second instant, they use the second entry, and so on. Agents of
the same class triggering simultaneously share one entry and compare against
the same global quality before commitment. Each class advances independently,
even when no candidate satisfies the upload condition. Indices reset on each
simulation run. This follows the paper's triggering-instant indexing; these
counts are distinct from the cluster-entry counts used in scenario generation.

After its sequence is exhausted, the class uses its separately specified
`max_thresholds[pair]`. This legacy name now denotes a fallback, not a bound on
the sequence. If omitted, each fallback defaults to 20. A supplied dictionary
must cover all classes and contain finite real values, without a range or
ordering restriction. A zero-horizon class uses its fallback immediately.
The same finite-only rule applies to SR upload thresholds and their fallbacks.
The existing `n * m` scaling in the Strategy 2 upload condition is retained.

The true diagnostic simulator's returned agents expose `upload_threshold`
and `upload_threshold_event` (one-based) after their upload condition is checked.
Raw collaboration and max-RSSI do not consume threshold sequences. For old
scenarios without `mdp_horizons`, add explicit class horizons before running
Strategy 2; their raw collaboration and max-RSSI simulations still work.

## Scenario contents and current limits

AP placement uses the paper's stationary Neyman-Scott process:

```python
simulation_params["N_APs"] = 30  # Expected AP count zeta, not a fixed count.
simulation_params["alpha_1"] = 30.0
simulation_params["ap_placement_sigma"] = 5.0  # Offspring disk radius, metres.
```

Parents form a Poisson point process of intensity `alpha_1 * N_APs / area`.
Each parent produces an independent Poisson number of offspring with mean
`1 / alpha_1`. APs are these offspring, displaced uniformly in a disk of radius
`ap_placement_sigma`. This displacement law and 5 m radius are the chosen
specification for the paper's otherwise unspecified displacement scale sigma.
Large `alpha_1` gives weak clustering and approaches a PPP; small values give
fewer parents and larger clusters. The actual AP count is random with expectation
`N_APs`, which remains 30 in the notebook. Both generation paths use this model.

Parents are sampled in a sigma-padded rectangle, then only offspring inside the
original deployment area are kept. This includes all outside parents that can
contribute APs, preserving stationary intensity at the boundaries without wrapping
or clamping positions. Counts are neither forced to 30 nor resampled automatically.
Class-limited generation rejects a realized count below the maximum requested AP
class size, since those horizons would be impossible to reach. Fixed-time generation
supports even an empty realization. Existing saved AP positions remain unchanged;
regenerate scenarios to use the new placement model. Explicit two-argument
`AP_placement_function(count, window)` callbacks remain available for custom or
legacy placements; these override the Neyman-Scott sampler.

AP activation uses the paper's alternating exponential periods:

```python
simulation_params["alpha_2"] = 4000.0  # Mean active duration in seconds.
simulation_params["alpha_3"] = 4000.0  # Mean inactive duration in seconds.
```

These replace the former AP on/off probability fields. The matching conversion
from the previous geometric model is `mean_seconds = time_step / probability`;
the notebook previously used `0.01 / 4000` for both probabilities and a `0.01`
second time step, giving means of 4000 seconds. Changing the STA time step now
does not change the AP-period distribution.

Active periods are independent exponential samples with mean `alpha_2`, and
inactive periods with mean `alpha_3`. All APs start active at zero, as specified
by the paper's first activation instant. Both class-limited and fixed-time
generation include every continuous AP transition alongside the STA update
grid, including multiple transitions between grid ticks. Stored AP intervals
retain their sampled ends; the final interval may extend past scenario stopping
time. These means must be positive and finite.

STA arrivals and sojourns also follow the paper:

```python
simulation_params["alpha_4"] = 40.0    # Mean network-wide interarrival time, seconds.
simulation_params["alpha_5"] = 1000.0  # Mean STA sojourn time, seconds.
```

Interarrival times are independent exponential samples with mean `alpha_4`;
each arrival creates a new STA with an independent exponential lifetime of mean
`alpha_5`. Departures do not gate new arrivals. The network starts empty, and
the first arrival follows an exponential delay. There is no `N_STAs` cap or
pool of devices that switch back on. The old STA on/off probability fields are
replaced by these two mean-duration fields in both generation paths.

The defaults preserve the old long-run aggregate arrival rate and mean active
population: 50 devices with mean 1000-second active and inactive periods gave
`50 / (1000 + 1000) = 0.025` arrivals per second. The matching Poisson mean
interarrival is 40 seconds, and `alpha_5 / alpha_4 = 25` is the long-run mean
number of active STAs. This is an aggregate-rate match, not a claim that the
two arrival processes have the same distribution. The empty initial state
introduces a build-up period instead of the old random initial population.

STA arrival and departure instants are included exactly between grid updates.
Sampled sojourn times are retained in full even when the scenario stops early;
trajectories are generated only as needed.
Old saved scenarios remain replayable but must be regenerated to use these
new stochastic models.

Mobility follows the paper's continuous-time grid random walk:

```python
simulation_params["alpha_6"] = 0.05  # Grid spacing / jump length, meters.
simulation_params["alpha_7"] = 10.0  # Gaussian smoothing distance, meters.
simulation_params["mobility_field_points"] = 25  # Number n of field control points.
simulation_params["sta_region_side_mean"] = 5.0      # Metres.
simulation_params["sta_region_side_variance"] = 1.0  # Square metres; std = 1 m.
```

These replace `mobility_lambda`, `delta`, and the old strip-based
`mobility_func_params` generator argument. Every new STA receives a separate
axis-aligned rectangle A_s inside the deployment area. Its width and height are
independent normal proposals with the configured mean and variance; the standard
deviation passed to the sampler is the square root of the variance. Given the
sides, its lower corner is uniform over positions where the entire rectangle fits.
Regions may overlap, and each region stays fixed for the STA's entire sojourn.

Nonpositive or oversized sides and placements whose alpha_6 lattice has no edge
are resampled. Thus the stored mean/variance parameterize the underlying normal
law, conditioned on physical feasibility; no clipping or side-length rounding is
used. With 5 +/- 1 m sides in the 50 x 50 m deployment these exclusions are rare.
Zero variance gives deterministic sides. Invalid parameters fail early; a 10000
attempt limit reports incompatible region/area/grid choices instead of hanging.
The sampled region is saved as `sta.area = (xmin, xmax, ymin, ymax)` and preserved
in scenario pickles and strategy copies. Both class-limited and fixed-time
scenario generation and the toy experiment use `mobility.STARegionSampler`.
Regenerate old scenarios to obtain individual regions.

Each STA starts uniformly on its region's
`alpha_6` lattice and moves to a uniformly chosen valid horizontal/vertical
neighbour after an exponential holding time. The walk cannot leave its region,
has no diagonal edges, and does not reflect or wrap at boundaries. Regions must
contain at least two neighbouring vertices.

One shared holding-time field is sampled per scenario: `n` control locations
are uniform over the simulation rectangle, with independent uniform marks in
[0, 1]. At a position u, their marks are averaged with Gaussian weights
`exp(-||u - w||^2 / (2 * alpha_7^2))` to obtain the mean holding time in seconds.
Numerically zero marks are redrawn (a probability-zero event in the continuous
model). Larger `alpha_7` smooths spatial differences; smaller values make the
nearest control points more influential. It is not a speed multiplier.

The movement settings in `simulation_parameters.py` are choices for this deployment,
not an exact conversion of the old persistent walk. The old model had neither
the same directions nor holding-time distribution. `time_step` remains a
simulation decision grid and does not set the new walk's jump frequency.

Exact mobility events are included in both generation paths. New STA
`trajectory` dictionaries are keyed by **absolute event times**; use
`sta.get_position(t)` for piecewise-constant position lookup. The sampled field
is saved as `scenario["mobility_field"]` and shared by the STA mobility models,
so all strategy runs replay the same generated movement and field. Old saved
grid-indexed trajectories remain readable through `get_position`.

Set an explicit horizon for **each** class in the simulation parameters:

```python
simulation_params["controller_capacity"] = (4, 3)
simulation_params["mdp_horizons"] = {
    (2, 2): 10,
    (2, 3): 20,
    (3, 2): 15,
    (3, 3): 30,
    (4, 2): 25,
    (4, 3): 40,
}
scenario = generate_and_save_scenario(simulation_params)
```

With `mdp_horizons`, the generator grows the network timeline incrementally;
`simulation_time_horizon` is unnecessary (and ignored if also present).
Generation stops at the first instant when **every class count is strictly
greater than its own horizon**, after processing all clusters at that instant.
A horizon of 10 thus requires at least 11 observations. Counts may overshoot:
classes that exceed their horizons continue while waiting for other classes.

An observation is entry into a class within a cluster: persistence over many
decision steps counts once, re-entry after a different class counts again, and
two clusters with the same class count separately. Repartitioning after an AP
activation change creates new clusters and new observations. Replacing STA
identities without changing class size starts a fresh agent for the new members,
but does not increase the class observation count. Single-STA clusters use
max-RSSI and are excluded from the MDP horizons.

The saved scenario includes `mdp_observation_counts`, `mdp_observations`
(`time, cluster identifier, MDP class`), `stopping_time`, `generated_duration`,
and `stopping_reason`. The final intervals end at the common stopping instant;
they may have fewer than 100 interactions and hence no completed episode.
All three strategies replay the same generated timeline. Their existing
`horizon` argument is only an optional decision-instant limit for debugging;
leave it at `-1` to replay the whole class-limited scenario.

Every manageable `(n, m)` pair with `2 <= n <= N` and `2 <= m <= M` must have
an explicit nonnegative integer horizon. Rare classes can require long runs.
Optionally set `max_generation_steps` to abort generation if targets remain
unmet; this raises an error listing the missing counts and does not save an
incomplete scenario as a successful result. Fixed-time generation is retained
for legacy parameter sets without `mdp_horizons`.
The guard counts timeline events (grid ticks, AP transitions, STA arrivals/departures,
and mobility jumps).

Scenarios store AP activation intervals, STA lifetimes and trajectories, possible
required data rates, clusters, controller schedules, and free-STA assignments.
The simulator copies scenario objects together to preserve node references
without modifying the source scenario. Existing scenario/result pickle files
are retained. Only load pickle files you trust.

Required data rates are currently sampled on each call, not saved as a fixed
demand history. Approximate mode generates OU episode rewards and does not train
or execute learned association policies. Its node associations therefore cannot
be used as true-simulation network-performance results. The notebook's Xi is a
demonstration matrix; calibration remains future work. PyMLE reseeds its random
generator internally, so setting the notebook seed alone does not reproduce
the approximate reward trajectories.

The simulations preserve the current reward-quality formula, instability metric,
and upload-count overhead. Full alignment with the paper's
system model, ADQ, spatial reuse, heuristic
optimization, and ns-3 integration remain subsequent work.

## Validation

Install `requirements.txt` in the project environment, then run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```


## Independent spatial-reuse toy experiment

`SR_toy_experiments.ipynb` uses only `spatial_reuse_dqn.InstantDQNAgent` (InstL),
with one agent per AP in a fixed-population 3-AP/5-STA scenario. All
APs use channel 38 and associations refresh by max-RSSI at the shared `time_step`.
The shared mobility field, per-STA rectangular regions, and required-rate choices
come from `simulation_parameters.py`; its defaults and RAPSOVA implementation
are unchanged. Seed 0 gives an illustrative initial population at all three APs,
without forcing associations or selecting a seed for throughput gains.

The notebook exposes `SIDE` in metres, setting its local `area_sides` to
`(SIDE, SIDE)`. The three fixed APs keep the same fractional positions, so their
separations increase with the square side. The shared sampler places each entire
STA rectangle within `[0, SIDE] x [0, SIDE]`; the grid walk keeps every trajectory
inside its rectangle. Rectangle side statistics and all other shared parameters
remain unchanged. Change `SIDE` and rerun configuration and subsequent cells to
regenerate the scenario. Larger areas reduce interference but can also weaken
desired STA-AP links, so spatial-reuse gains are not guaranteed. The action grid
was chosen for the original 50 m square; check the diagnostic table at other sizes.

The notebook now defaults to `ARCHITECTURE = "DQA"`: a state-action network in
`spatial_reuse_dqn/dqa_network.py` maps an interference history plus one CCA value
to a scalar Q-value. With the notebook settings it is 11 -> 20 -> 20 -> 1, with
ReLU hidden layers and a linear output. Actual CCA values are normalized as
`(dBm + 82) / 72`; irregular grids therefore retain physical spacing. Candidate
actions are evaluated together in one batched forward pass for greedy selection
and the Bellman target. Replay evaluates just the selected state-action pairs.
The reward, exploration and physical simulation are shared by all configurations.

Set `ARCHITECTURE = "DQN"` and rerun all notebook cells to recover the original
vector-output approximation. `DQNConfig` and agent class names are retained as
compatible APIs; `config.architecture` selects the approximator. Library defaults
remain DQN, and old checkpoints without this field load as DQN. New checkpoints
store the architecture and ordered CCA grid. The SR DQA implementation is isolated
from RAPSOVA. Earlier [learning diagnostics](spatial_reuse_dqn/LEARNING_NOTES.md)
used DQN; their numbers are not evidence of DQA stability or performance.

The new `spatial_reuse_dqn/toy_environment.py` provides log-distance radio links,
foreign-cell interference and the paper's SINR-to-rate table. Its lightweight
slotted access rule admits at most one transmitter per cell, with aggregate CCA
constraints checked for every admitted transmitter. Random priorities resolve
contention; packet backoff, collisions, ACKs and MAC overhead are omitted.
PHY table rates scale from 20 MHz to the configured bandwidth. Shared demand
draws feed persistent UL/DL fluid queues; this adapts the paper's saturated
traffic to the project's required rates. These assumptions are explicit in the
notebook, and results are not an ns-3 estimate or a reproduction of paper gains.

`spatial_reuse_dqn/toy_experiment.py` provides `train_spatial_reuse` and the
`train_instant_learning` / `train_episodic_learning` convenience functions. Only
InstL is used in the notebook; the library retains both schedules for other callers.
InstL updates after every device experience. EpL stores all experiences in a
sweep without changing its network, then performs exactly one replay minibatch
update. Epsilon decays per accepted transition for InstL and per completed sweep
for EpL, including replay warm-up; target copies count actual optimizer updates
for both. The algorithms use the same network architecture, initial per-AP
weights, physical trace and number of device sweeps. Their update counts differ
by design. EpL checkpoint save/load retains completed and pending sweep state.

The library's default five actions are `[-82, -72, -62, -52, -42]` dBm. The
notebook's action grid is editable. A physical diagnostic originally found that
ten choices from -82 to -70 produced identical contention: foreign
signals in the first 30 seconds of seed 0 were approximately -60.44 to -52.14 dBm.
`diagnose_cca_actions` compares uniform policies on identical trace slots and
reports distinct access/throughput behaviors before training. This check applies
to the tested trace, not all possible future states or mixed policies.

The library defaults to 100 history observations; the editable notebook retains
10 history observations, 100 reward slots and 20/20 hidden layers. Raw rewards
are delivered device throughput in Mbps; replay uses a fixed PHY-rate scale.
The training sweep count is editable, with progress bars. Per-AP exploration rates aim
for epsilon 0.05 at 70% of that budget, using initial device counts for InstL's
transition clock and one step per sweep for EpL. Handovers can shift InstL's
timing, so actual final epsilons are reported. Native library clocks/defaults
remain unchanged; `agent_config` also accepts a list of per-AP configurations.
The notebook's target copy interval is restored from 10 to the paper's 100
optimizer updates: a bounded three-seed ablation improved frozen-policy progress
without increasing network size. `training_seconds` excludes optional probes;
`probe_seconds` and `total_seconds` report their overhead separately.

Learning plots show mean reward per device decision and frozen greedy checkpoint
throughput on a fixed reserved 10-second trace. Optional `probe_start_slot`,
`probe_interval` and `probe_duration` configure these probes. At each checkpoint
(including untrained networks), queues/history are reset at the same reserved
slot, followed by a fixed-CCA history warm-up and the regular frozen evaluator.
Probes are outside training and final evaluation, never enter replay, and do not
advance training or consume its randomness. Raw cumulative sums remain in the
results and can be plotted with `PLOT_RUNNING_TOTALS`; positive running sums do
not plateau when a policy converges. These changes expose learnability and actual
progress, without guaranteeing monotonically improving rewards or a baseline gain.

At the end of the notebook, four bars compare max-RSSI with fixed CCA, InstL
without federation, InstL with Q=100 and InstL with Q=500. The three trained
InstL configurations are frozen over the same next 10 seconds. All four methods
use max-RSSI association and identical physical, traffic and contention traces.
The baseline fixes CCA at `FIXED_CCA_DBM` (-82 dBm by default), while learned
policies infer CCA thresholds. No learning, exploration or federation occurs in
this window. The multi-policy evaluator obtains
common initial queues and histories by replaying the fixed-CCA policy up to T
without learning, then gives each method a copy. This avoids choosing either
learner's training backlog for the comparison. The original single-result
`evaluate_sr_policies(training)` call still starts with that training state's
queues/history. For a comparison, pass a mapping of descriptive labels to training
results; several entries may use the same InstL learning cadence. The optional
`baseline_label` names the fixed-CCA baseline. All runs must share scenario,
training cutoff and physical protocol.
The final bar reports mean delivered UL+DL throughput per STA across all base
slots; the table also reports aggregate network throughput. No QDB, RAPSOVA
architecture selection, threshold-upload sequence or RAPSOVA response clock is
used by this independent experiment. All notebook cells are supplied unexecuted.

The notebook also contains a separate **federated spatial-reuse** section comparing
InstL without federation, Q=100 and Q=500 on the same scenario.
`train_spatial_reuse(..., federation_interval_slots=Q)` averages all AP online
models equally every Q physical training slots after the history warm-up, then
broadcasts the average into every online and target network. Rounds occur exactly
on their slot boundaries, including inside a control window; complete reward
windows and local update cadences remain intact. Local updates due at the same
instant precede aggregation. Replay, Adam state, RNGs and counters stay local;
the model exchange has no simulated latency or airtime overhead.

For this comparison, `common_initial_model=True` initializes all APs from AP 0's
seeded model in all three arms, including no federation. This keeps neuron
coordinates aligned for averaging and avoids different initial conditions between
arms. The earlier no-federation run now uses this same initialization and is reused
in the comparison; only Q=100 and Q=500 need additional training. Those runs start
fresh, not from already-trained weights. By default a standalone federated
run uses common initialization; ordinary independent runs retain their original
initialization unless requested otherwise. `spatial_reuse_dqn/federation.py`
implements model averaging; result `federation_events` records round slots, times
and local update counts. The cumulative-reward figure has one panel per AP and
the three InstL configurations in each panel. The final throughput section follows
all training and reports mean delivered UL+DL throughput per STA over the common
window, along with aggregate throughput and gains in its table.

## Joint RAPSOVA and federated spatial reuse

`RAPSOVA_meets_SR.ipynb` combines RAPSOVA association decisions with the AP-local
InstL CCA agents. `joint_simulation_params()` opts into the combined schedule;
the existing notebooks remain opt-out. All RAPSOVA classes and the four channel
classes (38, 46, 151, 159) have individual horizons of 10,000 in the joint defaults.
The notebook defines zero upload-threshold sequences of exactly those lengths,
and zero fallback thresholds. Physical CCA action values are a separate setting.

With `sr_enabled=True`, `generate_and_save_scenario` retains RAPSOVA's
`time_step + m**n / 4000` responses and adds independent 0.01-second SR boundaries.
`sr_decision_times_dict` maps each complete slot's start to its active AP IDs;
`sr_agents` maps persistent AP agent IDs to channel classes. Node activity,
positions, and AP partitions are shared with RAPSOVA. Original AP partition
indices are remapped when SR boundaries are inserted. Each SR channel contributes
one observation per scheduled aggregation round, every Q completed SR slots.
Empty or rejected rounds count; AP count and activity do not multiply this count.
Generation stops only when all RAPSOVA and SR counts strictly exceed their horizons.
`sr_aggregation_round_times` records the round boundaries. AP-slot counts remain
separate diagnostics in `sr_ap_slot_observation_counts`. For a deliberately shorter
toy trace, optional `generation_steps=N` saves a physical-event prefix and records
`stopping_reason='generation_step_limit'`; it does not claim unmet horizons passed.
The notebook leaves full horizon generation as the default and exposes this cap.

`joint_simulation.simulate_rapsova_sr` executes real RAPSOVA learning and SR
learning against the same live associations. SR makes one device decision per
active AP per slot, rotating through the AP and its current STAs. Other CCAs
persist. Activity and associations are sampled at slot starts and held within a
slot. A streaming adapter reuses `SpatialReuseEnvironment`'s queue/contention/PHY
kernel; different channels have zero mutual received power. STA queues and
histories follow handovers, and unassociated active STAs retain arriving traffic.
RAPSOVA keeps its existing load-balancing objective and state model; SR rewards
are delivered device Mbps, with fixed PHY-rate normalization inside replay.

The four SR global models are separate from the QDB. Every Q=1,000 absolute
physical slots, APs with optimizer updates since their last download may upload
to their channel. SR upload thresholds are consumed once per channel aggregation
round, including empty or rejected rounds. All candidates on a channel share
that round's threshold: zero accepts every eligible trained model; a positive threshold requires
its mean raw device reward since download minus the previous channel score to
strictly exceed that threshold. Accepted online models are averaged equally.
The channel score becomes the participants' mean score, and every active AP on
that channel downloads the global weights into its online and target networks.
Reactivated APs download the latest channel weights. Optimizer state, replay,
epsilon, and update counters remain local. All clients within a channel start
from common weights. No communication delay or airtime is charged in this toy.

`training_steps` caps master events and rounds the cutoff down to a complete SR
boundary. No unfinished local controller or partial federation round is flushed.
Results include the final QDB, four committed SR state dictionaries, AP reward
histories, federation logs, and delivered-throughput traces. Progress is shown
for generation, joint training, and evaluation.

`evaluate_rapsova_sr` compares frozen QDB plus channel-global policies with
max-RSSI plus fixed CCA over the next 10 seconds. Both arms begin with identical
saved queues/histories and consume equal exogenous draws. It never trains or
federates; frozen SR models come from committed globals, not local AP weights.
The reported metrics now use **the same `evaluate_network_policies` implementation
as `RAPSOVA_toy_experiments.ipynb`**: load-shared Shannon throughput per active STA
and Jain's index of AP required-rate sums within each saved cluster, averaged
across clusters and base-grid measurement instants. The evaluation window starts
at the first unprocessed master event, with the same demand stream, inference
schedule, and empty-network conventions. `network_evaluation.py` is restored
exactly from commit `d8cc67a`; its original API has no SR callback. Frozen SR
diagnostics replay its recorded associations on independent node copies after
primary measurement, so they cannot change the metric computation. Joint training
continues to interleave both learners on the same physical timeline.
Delivered UL+DL throughput remains separately named diagnostic data in
`sr_radio_history` and `mean_delivered_throughput_mbps`; it is not substituted
for the reported Shannon metric. The latter has no direct CCA dependence.
The notebook includes the two shared-metric bars and cumulative AP reward curves
grouped by channel. Updating this evaluation needs only rerunning its final cell
with the existing `training` result, not regenerating or retraining.
