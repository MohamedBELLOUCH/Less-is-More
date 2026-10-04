# RAPSOVA calibration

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
of its cluster's cells intersected with W. The project's normal-side sampler
is reused without clipping lengths. Conditioning on containment changes the
accepted side distribution. One sampled Gaussian holding-time field W is shared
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
Sigma = residual.T @ residual / (number_of_rows - 4)
```

The OU model is `dR = zeta_1 * (zeta_2 - R) dt + zeta_3 dB` with dt=1 episode.
PyMLE fits its exact transition density with positive lower bounds. Reward units
are scaled during numerical fitting and converted back before recording Y;
there is no additive shift. Inspect boundary fits and regression diagnostics.
Constant rewards, failed optimizations and rank-deficient designs raise errors
rather than silently removing observations. S must contain nonproportional alpha
pairs to identify both alpha columns; random draws can still leave a small design
rank deficient, in which case increase breadth or change the seed.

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
and contain at least four complete episodes. The dataset contains
`beta_1 * beta_2 * M` rows per channel.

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
APs cannot identify a positive OU volatility: their data remain saved and a
clear fit error is raised, without altering or skipping those observations.

The SR calibration implementation is in `model_calibration/sr.py`. It reuses
the existing SR controller, radio kernel, federation, geometry and statistical
fitting; the `SR_demo` folder is not involved.
