# Experiment 2: RAPSOVA and spatial reuse

Restart the kernel and run `Experiment_2.ipynb` from top to bottom. The first code
cell sets `SIMULATION_DURATION=500.0` seconds and `AP_PROP=0.5` (valid range `[0, 1]`). CPU training uses
the agreed `ns3_matched` Python radio; frozen evaluation uses native ns-3.

Retain the scenario recorded in Experiment 1's `figure_1_1.pkl`, including its
original channels, seed, 2000-second duration, activity, mobility and clustering.
RAPSOVA controls class `(5, 3)`. SR trains only a reproducible random subset of
APs originally assigned to channel 38: `ceil(AP_PROP * eligible AP count)`,
without replacement. All configurations share this subset. `AP_PROP=1` selects
every channel-38 AP, without selecting APs on other channels.

Non-participating APs and their associated STAs use **-81 dBm during training**.
SR participants retain the existing action set and initial -82 dBm. RAPSOVA-only
training uses -81 dBm everywhere. Upload thresholds are RAPSOVA `0/225` and SR
`0/10`; SR retains `Q=10000`. Eight configurations train independently, with
matching caches reused. Changing AP_PROP requires rerunning the scenario cell.

Training stops at 500 seconds without regenerating the deployment. Set
`SIMULATION_DURATION=None` to use its full duration. Changing this limit requires
rerunning the training cell; each duration has separate training cache entries.
Unfinished visits and SR rounds do not create uploads or completed metrics.

Evaluate frozen committed models over the last 10 seconds of training:
**490-500 seconds** by default, using the original deployment at those times.
**All active channel-38 APs** infer from the global SR policy,
including APs excluded from training. Other channels use **-62 dBm**. The
RAPSOVA-only evaluation uses **-62 dBm everywhere**. Native energy detection
remains -62 dBm. Each replay starts with empty queues and native association.

The four comparisons use `figure_2_1` through `figure_2_4` dictionaries, also
saved as `.pkl`. Each plotting cell contains its full editable style and saves
its PDF here with legends and no added margins. Each figure has **one overhead
axis**: `RAPSOVA overhead + observed SR overhead / AP_PROP`. Observed bytes and
selection metadata remain in the dictionaries; learning performance is unscaled.

Axes run clockwise from theoretical throughput: overhead, learning performance,
delivered throughput and Jain fairness. Normalization is shared across all eight
runs; fairness retains its natural `[0, 1]` scale. The final cell exports metrics,
histories, models and figures to a timestamped `results` folder. Full experiments
are left for the notebook user.

`AP_PROP=0` disables SR training; training APs keep the configured fixed CCA thresholds. SR overhead and learning performance are zero, so total overhead is RAPSOVA overhead. Rerun from the scenario cell after changing participation.

Completed channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by all notebooks. Experiment 2 and 3 network evaluations reuse the newest trained model when `AP_PROP=0`; the RAPSOVA-only baseline keeps fixed CCA. If none exists, evaluation requests SR training in any notebook first. The chosen file and digest are saved with evaluation and figure data.
