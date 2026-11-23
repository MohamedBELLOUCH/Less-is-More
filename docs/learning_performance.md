# Learning performance

The shared metric in `src/experiment_analysis/learning_performance.py` is the
arithmetic mean of eligible positive-exponent episode contributions in both
TEST and normal modes. The exponent multiplier remains 1, with no outer negation.

```
L_i = minimum reward over the client's latest two nonempty candidate visits
U_p = maximum episode reward among current candidate responses
z_i,p,r = (r - L_i) / (U_p - L_i)
score_i,p,r = exp(z_i,p,r)
learning_performance = sum(eligible scores) / number_of_eligible_scores
```

Each eligible episode contribution has equal weight across clients, events,
MDP classes and frameworks. We combine stored sums and counts before dividing;
we do not take an unweighted average of class or framework averages. Results
store `learning_performance_sum` and `learning_performance_count` alongside the
mean. With no eligible contributions, learning performance is zero.

A client contributes only after two nonempty visits and when `U_p > L_i`.
The upper reference includes rejected uploads. An empty candidate retains its
latest rewards if another candidate responds. Events without reward responses,
first visits, degenerate ranges and incomplete visits do not add to the count.
RAPSOVA identifies clients by their AP group within a class; SR uses physical
AP identities within a channel. Reward generation and upload gates are unchanged.

Simulation, Xi prediction, calibration comparisons, figures and optimization
use the same metric. `paper_metrics.class_paper_metrics` supplies upload
accounting; `cosmic_metrics` remains a compatibility alias. Overhead remains a
sum, including the existing SR-only AP_PROP correction.

Result metadata records `positive_exponent_episode_mean_unit_v1` in both modes.
Definition checks and source fingerprints distinguish the current metric from
historical negative-exponent results and cached sums.
Saved results and PDFs remain historical until rerun. Restart the kernel and run
from the top; scenario caches remain reusable. Experiment 1 can rescore its saved
raw episode rewards.

Optimization minimizes `(overhead, -learning_performance)`. Online bandits use
the current event's episode average and delayed upload cost. Their affine
cost is `(overhead/O, 1-performance)`; positive-exponent performance can exceed 1.
Total overhead includes all uploads; objective overhead preserves its existing
convention of excluding the final event for delayed feedback.

Radar normalization divides each mean by the largest compared mean. An all-zero
axis stays zero. Scatter and threshold-sweep plots use the raw mean. Statistical
averages over independent repetitions are separate from this metric definition.
The TEST switch selects simulation or Xi prediction; both use the same metric.
Experiment 1's main notebook has no TEST mode and uses exp(z), including its
transfer-learning figures. The separate threshold-sweep notebook respects TEST.
Calibration and other predictions without TEST also default to exp(z).
