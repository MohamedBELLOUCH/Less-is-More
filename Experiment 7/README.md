# Experiment 7

Open `Model_free_heuristic.ipynb` using the project Python environment. Edit
`simulation_parameters.json` and run the cells in order. Nothing runs on import.
Both bandit learning and evaluation use Xi-predicted rewards; no WLAN neural
network is trained. Scenario generation is still required once per configuration.

The notebook compares independent per-class RTS Scalarized UCB and Scalarized KG
agents with the existing MORBO and qNParEGO optimizers. UCB/KG are the unmodified
MIT-licensed Cosmic Octopi implementations in `third_party/cosmic_octopi_bandits`.
MORBO/qNParEGO use the project `optimization` extra, included by the root `requirements.txt`.

## Conventions

- Arms are normalized thresholds. Actual gates use `15*n*m*u` for RAPSOVA and
  `10*u` for SR, for all four algorithms.
- Feedback at event `p` credits the arm from `p-1` with `(-o[p-1], f[p])`.
  Pending feedback is discarded on independent scenario resets. No terminal
  reward is invented. Final reporting retains the existing diagnostic totals:
  all upload bytes and `sum(f)` (the first event has no learning contribution).
- Class agents have independent statistics and random streams. The Xi engines
  replay classes independently. Their logs are merged in scenario/time order
  to construct joint checkpoints, including all events tied at an instant.
- Cosmic's cost-mode bandits receive the equivalent affine coordinates
  `(o/O, 1-f/F)` with fixed per-class schedule/payload bounds. Both use the same
  positive scalarization directions and reference `(-0.01, -0.01)`.
- Threshold sequence lengths are medians of triggering counts in an odd number
  of saved training scenarios. Evaluation stops at each class's sequence length
  or available events, whichever comes first. An unseen class recommendation
  uses the maximum arm. Zero-length classes remain present in the dictionaries.
- UCB warms up every arm/direction pair; KG warms each pair twice. Rare classes
  may end before initialization finishes; the notebook reports their coverage.
  Increase the training duration or seeds to obtain more observations.
- Missing Xi matrices use the existing nearest-action-cardinality RAPSOVA
  fallback and channel-38 SR fallback, displayed in the notebook.

## RTS evaluation

Current bandit recommendations define per-class sets from which fixed Sobol
draws sample full threshold sequences. Additional constant rows use matching
quantiles of the class sets. BO supplies its current nondominated archive.
All candidates use the same separate saved evaluation scenarios and Xi noise
seeds. Objective pairs `(bytes, -sum(f))` are averaged **before** scalarization.

Fixed scales are schedule-based upper bounds summed over the median horizons;
the fixed minimization nadir is `(1.05*overhead_scale, 0)` by default. The radial
RTS estimator matches Cosmic's `pi/4 * mean(max_length**2)` over positive unit
directions. The reference never changes with the observed algorithm outcomes.

The plot uses checkpoint indices. Its budget table distinguishes bandit class
events/feedback updates from BO full-sequence evaluations; the curves do not
claim equal computational or sample budgets. No cumulative-maximum smoothing
forces the bandit curves to improve. This is a surrogate experiment, not a
coupled packet-level simulation or a throughput comparison.

## Persistence and failures

`Scenario/` contains reusable scenario pickles; `scenario_setup.json` records
settings, counts, medians and paths. `Results/` stores learned bandit states,
histories, BO archives, per-sequence Xi rollouts, comparison arrays and figures.
Caches include configuration, scenario identity, Xi contents and source hashes.
Completed evaluations are reused after interruption. Bandit/BO runs are cached
when complete; an interrupted learning/optimization run restarts its algorithm,
while already saved objective evaluations are reused.

Numerically unrepresentable Xi trajectories are recorded, not clipped or replaced
by another seed. Bandits keep completed finite feedback and stop the failed
class rollout. Held-out candidates require every prescribed realization to be
finite; incomplete candidates are excluded and counted. All-failed sets yield
NaN hypervolume. BO receives a dominated penalty for numerical failures so its
search can continue, but those flagged values never enter reported Pareto sets.
Other errors, such as incompatible configurations, remain explicit.
