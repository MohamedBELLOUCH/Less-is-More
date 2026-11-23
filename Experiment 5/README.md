# Experiment 5: calibration error

Use **[Experiment_5.ipynb](Experiment_5.ipynb)** for the paper. Restart the kernel
and run top to bottom. The first code cell sets simulation and prediction
evaluation durations, with **five scenarios, five Sobol
threshold tuples and five repetitions**. The paper setup is saved in
`paper_parameters.json`. No full experiment has been executed for this update.

The grid uses breadths **5, 10, 15, 20** and depths **2, 3, 4, 5** only for the
displayed classes: **(4,2), (5,3), (8,3), and SR channel 38**.
All 16 breadth/depth pairs are fitted, giving **64 fits** across the four classes.
Depth 1 is no longer included.
Calibration retains **20-40 episodes per RAPSOVA visit** and complete SR rounds;
the selected duration applies to the scenario-based comparisons. It does not shorten calibration visits.

The paper's alpha vector is `[10, 2000, 1000, 10, 20, 0.1, 10]`. DQN cutoff 32,
reward smoothing 10, controller capacity `(8,3)`, the `ns3_matched` Python radio
and SR `Q=10000` are retained. `AP_PROP=0.5` samples training clients independently
within their generated channels; other APs use -81 dBm. Only SR overhead is
divided by AP_PROP in both real and predicted measurements.

Each common Sobol class sequence has length `max(1, ceil(mean event count))`
across the five scenarios, with thresholds in `[0,60nm]` or `[0,10]`. A scenario
that outlasts a sequence uses the class maximum. The 125 real training results
are reused across the 16 fitted calibration pairs. Real runs retain the complete coupled
network; predictions and RMSPE summaries cover only the four displayed classes.
The 2,000 predicted comparisons use
independent seeds from real training and shared random numbers across grid pairs.
Prediction uses both Xi and Sigma. Its SR activity trace retains the existing
max-RSSI surrogate approximation. Completed work is cached independently.

Four dictionaries and matching PDFs, `figure_5_1` through `figure_5_4`, compare
overhead and learning-performance RMSPE for `(4,2)`, `(5,3)`, `(8,3)` and channel 38.
Each plotting cell contains its complete editable style and tightly cropped PDF
export. Zero reference values are excluded component by component, with their
counts saved. Failed predictions remain undefined rather than being dropped;
undefined cells display `N/A`. As soon as RMSPE is computed, the data cell saves
the best Xi for each displayed class with finite comparisons to `calibration_results.json`,
which Experiments 6 and 7 already read. Selection minimizes the root mean square
of overhead and learning-performance RMSPE within each class's completed sweep.
`calibration_results_metadata.json` stores the selected breadth/depth, both errors,
combined RMSPE, Xi, Sigma, calibration directory and comparison settings.
Failed or undefined comparisons preserve previously saved class entries.
These saves happen before plotting; the final cell also archives all matrices
and measurements.

Use **[Calibrate_all_MDP_classes.ipynb](Calibrate_all_MDP_classes.ipynb)** to fit all
14 RAPSOVA classes and four SR channels after Experiment 5 saves the four reference
pairs in `calibration_results_metadata.json`.
RAPSOVA shares breadth/depth within each architecture, using `(4,2)` for DQN,
`(5,3)` for DQA and `(8,3)` for AQL. All SR channels use channel 38's selected pair.
Each class gets its own Xi and Sigma, saved immediately under **Calibration matrices**
as per-class CSVs, combined JSON registries and metadata. Matching checkpoints resume
on rerun. The notebook does not run RMSPE comparisons or replace the paper's best-Xi
registry.

The older notebooks below remain standalone diagnostic utilities. Their saved
controls and plots are separate from the paper workflow above.

## Standalone calibration utilities

## Additional calibration-diagnostic heatmaps

`calibration_diagnostics.ipynb` now includes independent sections for RAPSOVA
classes `(3, 3)` (DQN) and `(8, 3)` (AQL), and SR channel 38. Run the setup and
the three RAPSOVA function-definition cells before these sections; there is no
need to rerun the original `(5, 3)` examples or erase their saved results.

Each section uses 10 scrambled Sobol threshold sequences in `[0, 1]`, depths
5–9, and breadths 1, 5, 9, 13. The real reference batch is trained once with a
separate tqdm bar per sequence and exact training caches; each of the 20 Xi
matrices then predicts that same batch. Three heatmaps report overhead,
learning-performance and combined RMSPE using the existing zero-reference rule.
Matrices, predicted pairs, error details and reference values are retained in
`mdp_33_grid`, `mdp_83_grid`, and `sr38_grid`. A failed/undefined cell never
masquerades as a zero error. All new notebook cells are initially unexecuted.

After each completed sweep, its export cell saves the Xi with the **lowest
combined RMSPE** in `Experiment 5/calibration_results.json`. This is a
plain JSON dictionary: RAPSOVA keys are `"(5, 3)"`, `"(3, 3)"`, `"(8, 3)"`, etc.,
and SR keys are channel numbers such as `"38"`. Each value is directly the
numeric 4×4 matrix. Re-exporting a class replaces only its entry and preserves
all others. Ties prefer fewer calibration visits, then smaller breadth/depth.
Incomplete sweeps and failed/undefined scores cannot replace a saved result.
Writes replace the file atomically; the detailed archives still retain all Xi
matrices for every configuration. The registry starts empty until results are
exported, and no matrices are invented or copied from a different class.

The notebook's final **Export completed calibration results** cell can also
save the best results already in the current kernel, including the original
`(5, 3)` sweep, without rerunning calibration, generation or prediction.

RAPSOVA inherits Experiment 1's saved settings. Only the `(8, 3)` section raises
its own controller capacity to admit eight STAs; canonical JSON files are not
changed. Every section has its own scenario cache. Horizon 10 ends immediately
after the 11th triggering instant, independently of the upload decisions.

SR uses a generated network with mobility and AP/STA on/off activity, restricted
to channel 38, with max-RSSI everywhere. `sr_simulation_parameters.json` supplies
the WLAN, agents, Q, episode length and exactly one fixed alpha pair, applied to
both calibration and evaluation. The scenario covers at least `(H+1)*Q*dt`
seconds, and training stops after round H+1, including empty/rejected rounds.
Only SR learns. `calibration_SR`, `F_SR`, and `F_pred_SR` expose the three stages.

SR prediction uses independent per-AP OU episode trajectories and the exogenous
activity/max-RSSI trace. It never reads the real reference's rewards or accepted
uploads. The existing upload score is **mean raw per-slot reward since download**,
whereas Xi and paper learning performance use **cumulative episode rewards**.
For partial-episode score windows the surrogate spreads a predicted episode total
uniformly over its active slots. Empty-BSS slots contribute zero traffic. This
within-episode approximation and calibration's always-active fixed populations
can introduce prediction error on the generated dynamic network; the diagnostic
measures that error without changing the real SR gate, FedAvg, or metric formulas.
Replay keeps optimizer warm-up, rejected-round score windows, reactivation
downloads, and local histories until another global model is downloaded.

Open `RAPSOVA.ipynb` with the project's Python environment and edit
`simulation_parameters.json`. Run the notebook cells to obtain **Xi** and
**Sigma** for each selected class. Nothing runs on import.

The default class is `(5, 3)`. Set `calibration.classes` to `"all"` for every
learned class under the controller capacity, or list several `(STAs, APs)` pairs.
Singleton STAs use max-RSSI in RAPSOVA and are not calibrated. CPU is the default.
The existing project requirements already include PyMLE and Shapely.
Progress is one plain text `trange` bar per class, counting the
`beta_1 * beta_2` calibration visits. There are no nested training bars or
per-episode messages.

## Algorithm and parameters

- `beta_1=12` independent breadth runs, each with fresh weights and epsilon 1.
- `beta_2=8` cluster visits per breadth run, carrying network weights and epsilon.
- `beta_3=20`, `beta_4=40`: uniform inclusive episode-count range for each visit.
- `episode_length=100` interactions per episode. Physical response intervals are
  exactly `time_step + m**n/4000`, including AQL. Episodes are reporting windows
  in a continuing mobile environment, as in the existing training implementation.
- `parameter_pairs` is S. One pair `(alpha_1, alpha_7)` is sampled uniformly per
  breadth run; it overrides the nominal top-level alpha values for that run.
  RAPSOVA currently fixes S to `[[30.0, 10.0]]` to match Experiment 1, so every breadth run uses that
  same pair while independently sampling deployments, mobility fields and weights.
- `beta` remains the existing reward smoothing parameter. Reward, architecture
  routing, radio, mobility and demand parameters are read from this JSON.

AP placement reuses the project's Neyman–Scott model. `N_APs` is the expected
number in W: the density is `N_APs / area(W)`; the parent density is alpha_1
times that density, with mean offspring 1/alpha_1 and uniform-disk radius sigma
(`ap_placement_sigma`). Deployments with fewer than m APs are redrawn.
Exactly K*m locations are sampled uniformly and partitioned by the existing
constrained K-means implementation. All original APs, including leftovers,
participate in the Voronoi tessellation.

Each STA rectangle is accepted only if its entire area is covered by the union
of its cluster's cells intersected with W. Adjacent Voronoi cells are united on
a numerical precision grid (5e-11 m for a 50 m window), eliminating floating-point
seams without filling physical holes or gaps. Rectangle proposals use the cluster
bounding box and a placement-density rejection correction to preserve the shared
normal-side model conditioned on containment. Sides are never clipped or resized;
the mobility lattice must still contain an edge. Proposals are checked in batches.
An exhausted attempt budget reports the breadth, cluster and dimensions; it is a
geometry-sampling failure, not evidence that Xi cannot be fitted. Larger breadths
test more independent layouts and can expose rare geometries missed by small runs.
Conditioning on containment changes the accepted side distribution.
One sampled Gaussian holding-time field W is shared
across all visits in a breadth run. Each visit starts new always-active STAs in
the saved regions. On/off parameters are retained for WLAN context but do not
apply to these fixed-membership clusters. AP channels are sampled using the
existing toy-cluster rule from the configured channel frequencies.

Training uses the existing architecture-specific agents, including AQL's proposal
and critic. Each visit constructs fresh optimizer/replay/target state, as a new
RAPSOVA subcontroller does. Epsilon carries over and decays in the agent's actual
`train_step` (0.999 after a successful update, minimum 0.1). There is no calibration
QDB upload gate: parameters always continue to the next visit, per the algorithm.

`radio_backend="python"` uses the shared analytical radio and reward. The default
is ns-3-matched path loss/noise with the Shannon-based reward; Python does not add
packet interference. The notebook uses this Python backend without any ns-3
setup or launch. No SR model is trained here.

## Matrix convention

Each visit first records its **incoming** history:

```
X = [previous_max, previous_visit_mean, alpha_1, alpha_7]
Y = [log(zeta_1), log(zeta_2), log(zeta_3), first_episode_reward]
Y ~= X @ Xi                         # no intercept
Sigma = residual.T @ residual / (number_of_rows - rank(X))
```

The OU model is `dR = zeta_1 * (zeta_2 - R) dt + zeta_3 dB` with dt=1 episode.
PyMLE fits its exact transition density with positive lower bounds. Reward units
are scaled during numerical fitting and converted back before recording Y;
there is no additive shift. Inspect boundary fits and regression diagnostics.
For one fixed positive alpha pair, fit the three identifiable columns
`[previous_max, previous_visit_mean, 1]`, then distribute the constant coefficient
over the two alpha rows using the minimum-norm solution. Xi remains 4 by 4 and
predictions still use `X @ Xi`, with no additional intercept. The effective rank
is three; the separate alpha effects cannot be identified. Use this matrix only
at the calibrated pair. With varying pairs, S must contain nonproportional pairs
and the design must have rank four.
Constant rewards, failed optimizations and any additional rank deficiency raise
errors rather than silently removing observations. Increase breadth/depth or
change the seed if the history columns do not provide independent observations.

After recording a row, previous_max becomes the maximum of itself and the current
episode rewards (starting at zero), and previous_visit_mean becomes their mean.
The first three predicted outputs must be exponentiated to obtain OU parameters.
**This schema differs from the legacy approximate simulator's Xi interface.**
The new results are saved separately and are not automatically installed there.

## Saved work

`Results/nN_mM/<signature>/` contains `Xi.csv`, `Sigma.csv`, `calibration.npz`,
`metadata.json` and `checkpoint.pkl`. Row/column names and units are in metadata.
Checkpoints include geometry, fields, rewards, fit diagnostics and both incoming
and outgoing network snapshots/epsilon per visit. Each trained visit is saved
before fitting, so an interrupted fit does not lose that training.

Every call rereads the JSON. An exact configuration/source/dependency match resumes
its saved visits. Changing configuration or source selects another signature;
changing `seed` creates independent runs. Only load checkpoints you generated.

Both the notebook and tests leave the existing experiments and metrics unchanged.

## Spatial reuse calibration

Open `SR.ipynb` and edit **`sr_simulation_parameters.json`**. This separate
configuration uses Python/CPU, the existing InstL DQA agents, five CCA choices,
0.01-second SR slots and max-RSSI associations. `calibration.channels` defaults
to `"all"`; use `["38"]` for one channel. N and M come from
`controller_capacity`, currently 8 STAs and 3 APs. All devices remain active.

The SR controls are beta_1, beta_2, Q, episode_length, parameter_pairs and the
existing agent configuration. Defaults are 12 breadth runs, 8 rounds per run,
Q=1000 slots and 100 slots per completed episode. Each AP therefore contributes
10 **episode cumulative rewards** to each round's PyMLE fit, not 1000 slot
rewards or a running cumulative prefix. Q must be a multiple of episode_length
and contain at least four complete episodes. There are
`beta_1 * beta_2 * M` recorded AP-round series per channel; constant series
are retained in the checkpoint but excluded from the OU regression dataset.

Per breadth run, generate cluster/region pairs with n=N and m=M, sample one W,
and choose one cluster uniformly. That cluster, the field, mobility clock,
queues and local learners persist across all depth rounds. All AP decisions
use one shared physical slot and complete their learning updates before the
simultaneous upload. Every AP participates in the equal-weight average,
including clients still filling replay. The received weights synchronize
online and target networks; local optimizer, replay and epsilon clocks remain
intact. Exploration follows the existing InstL exponential decay, with fresh
agents and a fresh global model only at the next breadth run.

All AP rows in a round share the same incoming x1 and x2. Each has its own
log-OU estimates and first episode reward. Then x1 takes the maximum across
all earlier/current AP episode rewards (initially zero), and x2 takes the
current round's mean over APs and episodes. The shared no-intercept regression
and residual covariance estimator are reused. AP rows in the same round are
correlated; they should not be treated as independent experimental runs when
constructing uncertainty intervals.

`Results/SR/channel_<channel>/<signature>/` stores Xi, Sigma, the regression
dataset with breadth/round/AP indices, metadata and a resumable checkpoint.
The checkpoint includes local agents (replay, optimizer, RNG and exploration),
radio state, geometries, W, episode rewards, uploaded model copies and global
averages. It is written before fitting each completed round. Constant-reward
AP-rounds cannot identify positive OU parameters (an AP with no associated STAs
can have all-zero rewards). Such series are marked in `ou_exclusions` in the
checkpoint and `excluded_rows` in the final metadata, and omitted only from the
Xi regression. Their raw rewards, training, uploads and contributions to x1/x2
are unchanged. A later nonconstant round from the same AP is fitted normally.
The fitted model describes the nonconstant series, not the idle zero-reward
case. Notebook diagnostics display all exclusions; comparison plots keep all
recorded rounds and identify excluded rounds in the comparison table. Other
fit failures and insufficient identifiable regression data still raise errors,
with completed training saved for resumption.

The SR calibration implementation is in `model_calibration/sr.py`. It reuses
the existing SR controller, radio kernel, federation, geometry and statistical
fitting.

## RAPSOVA overhead / learning diagnostic

`RAPSOVA_calibration_diagnostic.ipynb` inherits the saved settings from
`Experiment 1/Experiment_1.ipynb` and `Experiment 1/simulation_parameters.json`.
Save edits to those files before rerunning the diagnostic. There are no separate
WLAN or training controls to drift from Experiment 1. The diagnostic JSON holds
only the Xi result directory and prediction-seed offset.

Current inherited settings include 30 APs, capacity (7, 3), alpha_1=30,
alpha_7=10, alpha_4=20, duration 2000 s, seed 42, thresholds 0 and 1, fixed
CCA -82 dBm and Python training. The Python training reward is `legacy`, as
selected by the absence of a top-level reward_mode in Experiment 1's JSON;
the ns3 subsection's Shannon mode does not override Python training.

The diagnostic reuses the latest compatible scenario in `Experiment 1/Scenario`
with Experiment 1's exact cache rule. Its real phase calls the implementation in
`experiment_analysis/single_class.py`, extracted from Experiment 1's simulation
cell with optional sequence support; definition-parity tests protect its
unchanged constant-threshold path. This retains the
fixed-CCA radio callback, response clock, episode lengths and max-RSSI fallback.
The source Experiment 1 notebook and metric formulas have not been altered.

The functions `run_real_training(...)` and `run_xi_prediction(...)` return
`(overhead_bytes, mean_learning_performance)`. `return_details=True` returns
histories, the QDB and paper metric events. Prediction uses its own Xi rewards,
quality state and accepted-model ancestry; it does not read real-run rewards.
Both use the existing `class_paper_metrics` implementation.

RAPSOVA's calibration JSON is aligned to these WLAN/reward settings, retaining
breadth 1 and depth 5 and exactly one alpha pair, (30, 10). Existing saved Xi
matrices at (5, 5) with Shannon rewards remain intact. Rerun `RAPSOVA.ipynb` to
produce a compatible Xi. Real diagnostic training can proceed without one;
prediction reports incompatibilities instead of silently applying an old fit
or changing the scenario parameters. The setup displays the selected Xi and
any differences, and reloads saved calibration after a new fit completes.

The notebook provides simple trange bars, comparison bars and RMSPE for each
metric. Zero reference values are counted and excluded from percentage-error
denominators; mean absolute error is also reported. All-zero references yield
NaN RMSPE. Real training caches, QDB snapshots and diagnostic reports are under
`Results/RAPSOVA_calibration_diagnostic/`. No generation or training runs on import.

## Three-function diagnostic notebook

`calibration_diagnostics.ipynb` provides a smaller, sequential interface in its
**Functions** section:

- `calibration(breadth, depth, MDP_class)` returns the 4-by-4 Xi matrix for one
  class, using the existing resumable calibration procedure.
- `F(scenario, MDP_class, sequence)` returns actual class uplink overhead in
  bytes and mean learning performance, using Experiment 1's training loop.
- `F_pred(scenario, MDP_class, Xi, sequence)` returns the same metrics from
  autonomous OU rewards predicted by the explicitly supplied Xi.

Each definition is immediately followed by an unexecuted example. Defaults are
class (5, 3), breadth 1 and depth 5. The F example reuses Experiment 1's scenario
cache and selects a prefix ending at the second class upload instant containing
completed episodes. Prediction uses precisely the same prefix and sequence.
Change `TEST_UPLOAD_EVENTS` to extend this example; the functions themselves
process the entire scenario passed to them, without a hidden step limit.

WLAN settings are read from Experiment 1's saved JSON. Calibration-specific
defaults come from this folder's `simulation_parameters.json`; breadth, depth
and class are overridden by the function arguments, and the single alpha pair
comes from Experiment 1. The source files are not overwritten. Parameter
snapshots and real training caches are in `Results/calibration_diagnostics/`;
Xi and resumable calibration visits use the usual `Results/nN_mM/` folders.

These functions use Python/CPU and simple trange bars. A sequence must contain
one finite threshold per selected-class triggering instant (including triggers
without completed episodes). Simultaneous uploads share one threshold; missing
or extra entries raise before training. `class_upload_times` exposes the schedule.
Both evaluations retain the strict upload gate and existing paper metric formulas.
This diagnostic does not introduce an SR learner.

The notebook's **Evaluations** section samples 10 scrambled Sobol threshold
sequences in [0, 1], with one coordinate per class triggering instant. It uses
the loaded `scenario` as `EVALUATION_SOURCE_SCENARIO`. Set `HORIZON` in the
sampling cell (default 10). Training and prediction process the entire triggering
instant numbered HORIZON + 1 and stop immediately afterward, with no later
simulation steps or forced uploads of unfinished visits. Simultaneous uploads
count as one trigger regardless of acceptance; visits without completed episodes
also count. A horizon of 10 therefore samples 11 thresholds per sequence. An
insufficient source scenario raises before training instead of silently ignoring
the horizon. Changing HORIZON requires rerunning the sampling cell.

The sample is a reproducible 10-point prefix
of a 16-point Sobol draw; only the complete power-of-two draw has full balance.

For every sequence, it collects both `F` and `F_pred` on the same scenario/class
and displays actual and predicted overhead/performance pairs side by side.
The final test cell computes RMSPE for each metric and a pooled RMSPE over both
metrics, using real values as the reference. Zero reference values are excluded
and their counts reported; all-zero references give NaN. This batch is left
unexecuted, with the existing real-training cache. Each real evaluation opens its
own `Sobol i/10 training` tqdm bar before cache lookup and setup. The total counts
master simulation instants through the cutoff, and advances after each completes;
these are simulation steps, not optimizer updates. Cached results are labeled
`cached; no retraining`. Prediction adds no extra bar in the batch.

Rerun setup and the F/F_pred definitions to refresh helpers in an existing kernel,
then rerun the Sobol sampling and paired-evaluation cells. Existing Xi and scenario
objects can remain in memory; calibration and generation need not be rerun.

The third section, **Parameter investigations**, defines `Sobol_evaluations=10`,
`depth_values=np.arange(5, 10)` and `breadth_values=np.arange(1, 15, 4)`.
This gives 20 admissible depth/breadth combinations. For each one, it calls the
existing `calibration` function and stores Xi in `Xi_by_depth_breadth[(depth, breadth)]`.
It then predicts the same ten Sobol sequences with each matrix (200 predicted
evaluations), reusing the existing real metric pairs without rerunning F.

The scenario prefix, selected class, horizon, Sobol sequences and prediction seed
are held fixed across the grid. Calibration retains its ordinary JSON defaults,
single alpha pair and saved-result cache. The earlier Xi remains unchanged.
Three annotated heatmaps show overhead, learning-performance and pooled RMSPE,
with depth along rows and breadth along columns and a shared percentage scale.

`investigation_results` includes the status/error for every grid point;
`predictions_by_depth_breadth` stores predicted metric pairs and
`rmspe_by_depth_breadth` includes zero-reference exclusions. Invalid parameter
pairs, numerical calibration/prediction failures and undefined RMSPE appear as
labeled grey cells, never as zero error. Real evaluations must be complete and
match the selected Sobol design before this section can run. All new cells are
left unexecuted, with simple progress bars for calibration and prediction.

`AP_PROP=0` disables SR training; training APs keep the configured fixed CCA thresholds. SR overhead and learning performance are zero, so total overhead is RAPSOVA overhead. Rerun from the scenario cell after changing participation.
SR calibration jobs are skipped at zero participation; SR error plots show N/A because their reference metrics are zero.

Completed channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by all notebooks. Experiment 2 and 3 network evaluations reuse the newest trained model when `AP_PROP=0`; the RAPSOVA-only baseline keeps fixed CCA. If none exists, evaluation requests SR training in any notebook first. The chosen file and digest are saved with evaluation and figure data.


## TEST model recovery

In Experiment_5.ipynb, TEST=False retains ordinary calibration and Simulate references. TEST=True uses TEST_Xi_matrices.json to generate calibration reward paths through Predict. The existing OU maximum-likelihood fit and regression recover new Xi matrices from those rewards. Source Xi coefficients are not regression targets.

Reference measurements use fresh source-Xi Predict realizations; comparisons use recovered Xi on the same scenarios and threshold sequences. Calibration, reference and comparison random streams are separate. TEST adds no regression residual noise; intrinsic OU randomness remains. Normal mode retains its fitted Sigma. TEST_BOUND_REWARDS applies physical reward limits and records every affected forecast.

The notebook duration controls and five scenarios/tuples/repetitions are retained. Calibration keeps complete visits/rounds; depths are 2, 3, 4, 5. Recovered matrices, selection metadata, caches and figures are stored separately under Results/paper_calibration_error/TEST. Ordinary calibration_results.json remains the source for Calibrate_all_MDP_classes.

Scenario caches retain only the latest complete object, regardless of seed or setup. Current multi-scenario batches remain in memory; their seeds and content digests identify each realization. Editing this notebook runs no experiments.


The scenario cell displays completed RAPSOVA episodes and clients with repeated reward-bearing visits, before calibration starts, and saves comparison_coverage.csv. Successful calibration does not imply usable comparison measurements. RMSPE is undefined when every reference value is zero; the figure-data table reports that reason explicitly. More calibration depth cannot repair missing class activity in the comparison scenarios.
