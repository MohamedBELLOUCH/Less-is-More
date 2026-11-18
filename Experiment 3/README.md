# Experiment 3: all frameworks, all MDP classes, one threshold

Restart the kernel and run `Experiment_3.ipynb` from top to bottom. The first
code cell sets `SIMULATION_DURATION=500.0` seconds and `AP_PROP=0.5`.
Training uses the agreed `ns3_matched` Python radio;
evaluation uses native ns-3. Full runs are left for you to execute.

The notebook retains the deployment recorded by Experiment 1's `figure_1_1.pkl`:
seed 42, 2000 seconds, physical nodes, original channels, activity, mobility and
AP partitions. It rebuilds controller schedules for capacity `(8,3)` and caches
them separately. DQN cutoff 32, reward smoothing 10 and SR `Q=10000` are retained.

Training uses the first 500 seconds. Set `SIMULATION_DURATION=None` to use the
full scenario. Changing this limit requires rerunning the training cell, with
separate cache entries for each duration. Unfinished visits and SR rounds do not
create uploads or completed metrics.

Equation 56 specifies five independent runs: all thresholds zero, then only
RAPSOVA `(4,2)`, `(5,3)`, `(8,3)` or SR channel 38 at its highest threshold.
Their high thresholds are 120, 225, 360 and 10, respectively. All other thresholds
remain zero. All 14 RAPSOVA classes and four SR channel classes are enabled.
Unvisited classes are recorded with zero visits. Missing figure classes are
reported without stopping a shortened run; their isolated threshold comparisons
are inactive. The retained deployment has no `(8,2)` visits. With `AP_PROP=0`,
empty SR training channels are expected and do not block training.

Sample `ceil(AP_PROP * eligible AP count)` SR clients independently within each
channel, without replacement, using the same seed in every configuration.
`AP_PROP=1` selects every AP. Non-participants and their associated STAs use
**-81 dBm during training**. Participants retain their existing SR action set.
Changing AP_PROP reuses the physical/controller cache and changes the client
selection and training cache. The default sample contains 18 of the 34 APs.

Frozen evaluation replays the last 10 seconds of training, **490-500 seconds**
by default, using the original deployment at those times.
Every active AP, including non-training APs, uses its channel's committed global
SR policy. Fixed-CCA defaults are **-62 dBm**. Each run starts with empty packet
queues and native association; all runs share activity, mobility and demands.

Four two-curve radar plots compare all-zero thresholds against each isolated
high threshold. Data dictionaries `figure_3_1` through `figure_3_4` are saved as
`.pkl`; each plotting cell contains its entire editable style and writes its
matching PDF here. Legends, square canvases, serif fonts, axis order and tightly
cropped PDF exports follow Experiment 2.

Each figure has **one overhead axis**: `RAPSOVA overhead + observed SR overhead /
AP_PROP`. Observed bytes, per-class components and sampling metadata remain in
the saved dictionaries. Learning performance is not scaled. All five metrics
cover the whole network, with common normalization across the five runs; Jain
fairness retains its natural `[0,1]` range. The final cell exports full histories,
models, metrics, figure dictionaries and PDFs to a timestamped results folder.

`AP_PROP=0` disables SR training; training APs keep the configured fixed CCA thresholds. SR overhead and learning performance are zero, so total overhead is RAPSOVA overhead. Rerun from the scenario cell after changing participation.

Completed channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by all notebooks. Experiment 2 and 3 network evaluations reuse the newest trained model when `AP_PROP=0`; the RAPSOVA-only baseline keeps fixed CCA. If none exists, evaluation requests SR training in any notebook first. The chosen file and digest are saved with evaluation and figure data.
