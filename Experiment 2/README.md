# Experiment 2: RAPSOVA and spatial reuse

Restart the kernel and run `Experiment_2.ipynb` from top to bottom.
The opening controls set `TEST`, `FORCE_CHANNEL_38`, `SIMULATION_DURATION` and
`AP_PROP` (valid range `[0, 1]`). `FORCE_CHANNEL_38=True` places all APs on channel
38 before sampling SR clients; `False` retains their generated channels. Rerun
from the opening cells after changing this switch.
Training uses the agreed `ns3_matched` Python radio; frozen evaluation uses
native ns-3. With `TEST=False`, the notebook runs `Simulate` followed by `Evaluate`.

Set `TEST=True` and rerun from the top to use `Predict` with
`../Experiment 5/TEST_Xi_matrices.json`, without regression noise. Backend setup
and network evaluation are skipped; theoretical throughput, delivered throughput
and Jain fairness are zero in the figures. Durations, thresholds, AP sampling,
SR overhead correction, the factor-1 learning metric and plot styles still apply.
Prediction exports use separate `results/prediction_...` folders and record their
Xi source; they do not save trained policies.

Learning performance averages `exp(-(reward-lower)/(upper-lower))` over eligible episodes,
candidate clients, events and classes, with exponent multiplier 1. Each client's
lower reference covers its latest two nonempty candidate visits; the upper
reference is the maximum reward among current candidate responses, including
rejected uploads. See [the shared definition](../docs/learning_performance.md).
The metric version is stored with results and figure dictionaries. Radar plots
normalize the display by the maximum across compared configurations.

Retain the scenario recorded in Experiment 1's `figure_1_1.pkl`, including its
seed, saved duration, activity, mobility and clustering. With
`FORCE_CHANNEL_38=True` (the default), prepare a cached copy with every AP on
channel 38. With `False`, retain the original channels. Both modes preserve
the saved Experiment 1 scenario and use separate derived scenario caches.
The scenario cell reports `Loaded cached scenario` or `Saved scenario cache`
and its `.pkl` path under `Experiment 2/Scenario`. Identical source data,
physical settings, seed, channel choice and AP sample reuse the saved file,
including across kernel restarts. Changing only `TEST`, upload thresholds,
the learning metric, plot styles or `SIMULATION_DURATION` reuses the scenario.
Every parameter reload takes the duration from that figure's source metadata,
so a 1000-second Experiment 1 deployment can be reused despite a different
generation horizon in Experiment 2's JSON. `SIMULATION_DURATION` sets the run cutoff.
RAPSOVA controls class `(5, 3)`. SR trains only a reproducible random subset of
APs on channel 38 after applying the switch: `ceil(AP_PROP * eligible AP count)`,
without replacement. All configurations share this subset. With channel forcing
enabled, all APs are eligible; `AP_PROP=1` trains all of them and `AP_PROP=0`
trains none. Training, prediction and frozen evaluation use the same channel
assignment.

Non-participating APs and their associated STAs use **-81 dBm during training**.
SR participants retain the existing action set and initial -82 dBm. RAPSOVA-only
training uses -81 dBm everywhere. Upload thresholds are RAPSOVA `0/900` and SR
`0/10`; SR retains `Q=10000`. Eight configurations train independently, with
matching caches reused. Changing AP_PROP requires rerunning the scenario cell.

Training stops at `SIMULATION_DURATION` without regenerating the deployment. Set
`SIMULATION_DURATION=None` to use its full duration. Changing this limit requires
rerunning the training cell; each duration has separate training cache entries.
Unfinished visits and SR rounds do not create uploads or completed metrics.

Evaluate frozen committed models over the last 10 seconds of training:
ending at the selected cutoff, using the original deployment at those times.
**All active channel-38 APs** infer from the global SR policy,
including APs excluded from training. Other channels use **-62 dBm**. The
RAPSOVA-only evaluation uses **-62 dBm everywhere**. Native energy detection
remains -62 dBm. Each replay starts with empty queues and native association.

The four comparisons use `figure_2_1` through `figure_2_4` dictionaries, also
saved as `.pkl`. Each plotting cell contains its full editable style and saves
its PDF here with legends and no added margins. Each figure has **one overhead
axis**: `RAPSOVA overhead + observed SR overhead / AP_PROP`. Observed bytes and
selection metadata remain in the dictionaries; learning performance is unscaled.

Figures 2.1-2.4 fix the threshold tuples in this order: no high-threshold
classes, only `(5,3)` high, only "Channel 38" high, then both high. The notebook
displays them in reverse order: 2.4, 2.3, 2.2, then 2.1, preserving each figure's
filename and editable metric dictionary. Every figure compares SR only,
RAPSOVA only, then both frameworks. Legends show only the
enabled class set `X`, with quotation marks around "Channel 38". The threshold
tuple is left to the paper caption.

Each plotting cell is preceded by `normalized_metrics_2_N`, containing three
zero-initialized lists for "Mean throughput", "Jain fairness" and "Delivered
throughput". Entries follow the same SR-only, RAPSOVA-only, joint order and are
used directly as normalized radar values. Overhead and learning performance
retain their calculated values. Saved figure dictionaries retain the measured
values, calculated normalization and explicit overrides separately.

Axes run clockwise from the single-line "Mean throughput" label: overhead,
learning performance, delivered throughput and Jain fairness. The final cell
exports metrics, histories, models and figures to a timestamped `results` folder.
Full experiments are left for the notebook user.

`AP_PROP=0` disables SR training; training APs keep the configured fixed CCA thresholds. SR overhead and learning performance are zero, so total overhead is RAPSOVA overhead. Rerun from the scenario cell after changing participation.

Completed channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by all notebooks. Experiment 2 and 3 network evaluations reuse the newest trained model when `AP_PROP=0`; the RAPSOVA-only baseline keeps fixed CCA. If none exists, evaluation requests SR training in any notebook first. The chosen file and digest are saved with evaluation and figure data.

The bottom section prepares `figure_2_5` and combines the four radars in a single
20.8 x 5.3 inch figure. It uses the current `normalized_metrics_2_1` through
`normalized_metrics_2_4` values, one centered three-column legend at the top,
and small `(a)`-`(d)` threshold-tuple labels below the panels. From left to right,
the panels show both classes high, only "Channel 38" high, only `(5,3)` high,
then no high-threshold classes. The plotting cell
contains all style controls and saves `figure_2_5.pdf` and `figure_2_5.pkl` in this
folder. The drawing canvas is 20.8 x 5.3 inches; PDF export includes the raised
legend and all labels with a 0.02-inch padding, so the page bounds adapt to their
positions. No training is needed to redraw it from the existing figure data.
