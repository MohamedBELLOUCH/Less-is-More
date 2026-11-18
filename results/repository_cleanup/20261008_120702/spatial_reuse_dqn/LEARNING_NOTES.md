SR toy learning investigation
=============================

These measurements used the original vector-output **DQN** architecture. The
notebook subsequently switched its default to state-action **DQA** at the user's
request. The following results are historical DQN diagnostics, not DQA results.

The main problem was an action range with no effect on contention. In the first
30 seconds of the default seed-0 scenario, foreign-cell received powers ranged
from approximately -60.44 to -52.14 dBm. Every previous action (-82 through -70
dBm) blocked all concurrent foreign transmissions. Their complete throughput
traces were identical, with one active transmitter and 132.13 Mbps mean network
throughput. Moving the thresholds still lower cannot create a learning signal.

The notebook now uses five thresholds: `[-82, -58, -55, -52, -48]` dBm, covering
the relevant sensed-power range. A diagnostic table compares uniform CCA policies
on identical initial trace slots before training. Equivalent policies share a
behavior group. This diagnostic is specific to the trace and uniform policies;
it does not prove equivalence of arbitrary mixed thresholds in future conditions.

With the old exponential epsilon decay of 0.001, EpL still explored with
probability 0.819 after 200 sweeps. InstL also remained largely exploratory.
The new per-AP rates aim to reach epsilon 0.05 at 70% of the training budget,
using initial device counts for InstL and the sweep count for EpL. This leaves
the remaining budget for mostly greedy behavior. Handovers can shift InstL's
timing; actual final epsilons are displayed. The two original learning cadences
and their native decay clocks remain intact.

The target-network copy interval is restored to the paper's 100 optimizer updates
from the notebook's previous 10. A predetermined three-seed ablation supported
this change. Hidden layers remain 20/20, observations remain interference histories,
and the standard DQN Bellman update and reward formula are unchanged. Increasing
network size was not needed to address the primary failure.

A sum of positive rewards continues increasing even after convergence. The main
plots therefore show raw and trailing-mean reward per device decision, plus frozen
greedy checkpoint throughput on one reserved 10-second trace. Checkpoint 0 is the
actual untrained network, not an artificial low starting value. Each probe uses
identical reset queues, a fixed-CCA history warm-up, future exogenous inputs and
the regular evaluator. Probes never train, advance the training environment or
consume its random streams. Raw reward sums are retained and optionally plotted.

Bounded validation used seeds 0, 1 and 2, 160 sweeps, 30 reward slots and 10 history
samples. These are shorter runs than the notebook's 200 sweeps and 100 reward
slots. All seeds are included; no favorable checkpoint or seed was selected.
With the new grid, calibrated exploration and target interval 100:

| Measurement, averaged across the three seeds | InstL | EpL |
| --- | ---: | ---: |
| Mean device reward, first 20 sweeps (Mbps) | 12.71 | 12.45 |
| Mean device reward, last 20 sweeps (Mbps) | 16.74 | 16.23 |
| Frozen greedy network throughput before training (Mbps) | 89.87 | 89.87 |
| Frozen greedy network throughput after 160 sweeps (Mbps) | 124.46 | 122.62 |
| Fixed-CCA network throughput on the same probe (Mbps) | 129.82 | 129.82 |

The [validation figure](../docs/sr_learning_validation.png) shows every seed and
the mean checkpoint curves, including the target-interval ablation. Results show
learning and a clearer leveling-off trend, but not a guaranteed monotone plateau
for every AP, and not a gain over fixed CCA in these experiments.

Aggressive reuse can reduce SINR enough to lower delivered throughput in this
topology. The toy retains finite required rates and persistent queues, whereas
the paper assumes saturated traffic. Independent local objectives, peer policies
changing during training and interference-only observations are further limits.
If substantial fluctuations remain in longer experiments, the next controlled
comparison should test richer observations (desired-link quality, traffic/queue
state and device role) as an explicit extension of the paper, rather than alter
rewards or plot offsets to create a desired curve.

Validation: 167 unit tests passed, including new physical-action and probe-isolation
checks, and all notebook cells ran with bounded overrides. The full notebook is
left unexecuted for the user. RAPSOVA modules and shared simulation parameters
were not changed by this investigation.
