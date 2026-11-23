# Experiment 3

Run `Experiment_3.ipynb` from top to bottom. Keep the notebook's TEST,
SIMULATION_DURATION and AP_PROP controls as desired.

The four panels select the highest threshold for `(4,2)`, `(5,3)`, `(8,3)`
and "Channel 38", respectively. These thresholds are 480, 900, 1440 and 10;
other enabled classes use zero. Each panel compares:

- RAPSOVA + SR, with every MDP class enabled (X = C).
- SR + max-RSSI association, with every SR channel class enabled.
- RAPSOVA + fixed CCA at -81 dBm, with every RAPSOVA class enabled.

There are ten distinct runs: four joint, four RAPSOVA-only and two SR-only.
The SR-only all-low result is reused in the first three panels. Disabled
frameworks perform no training and contribute no overhead or learning scores.

The retained Experiment 1 deployment and extended class schedules are cached.
AP_PROP samples SR clients independently per channel; non-participants use
-81 dBm. Frozen evaluation covers the final ten seconds of the simulated
prefix, using all eligible APs for enabled SR policies. RAPSOVA-only keeps
-81 dBm throughout training and evaluation. AP_PROP=0 retains the shared
channel-38 cache fallback for enabled SR policies, never for RAPSOVA-only.

TEST uses Xi predictions without regression noise and skips network evaluation;
raw throughput, delivered throughput and fairness placeholders remain zero.
For the plots only, TEST sets the joint reference to 1, throughput and fairness
to 0.73 without RAPSOVA, and delivered throughput to 0.87 without SR.
`TEST_PLOT_DEGRADATION` controls these illustrative values; figure dictionaries
retain the original calculated values and record the overrides. Normal runs
use the evaluated metrics. Overhead and learning performance are not overridden. Learning performance
averages exp(z) in both modes, with unchanged reward references.

Figure dictionaries `figure_3_1` through `figure_3_4` hold the panel data;
`figure_3_5` combines them in the requested order. Each plotting cell contains
its complete editable style and saves a matching PDF. The combined canvas is
20.8 by 5.3 inches, with one horizontal legend above and labels (a)-(d) below.
The PDF export includes the raised legend and all labels.

Metrics share normalization across all ten runs; Jain fairness retains its
natural scale. One overhead axis reports RAPSOVA + SR / AP_PROP (RAPSOVA only
when AP_PROP=0). The final cell exports histories, metrics, figure dictionaries
and PDFs to a timestamped results folder. Existing results remain historical
until the updated notebook is run.

`TEST_BOUND_REWARDS=True` limits Xi forecast rewards before they feed subsequent
predictions. RAPSOVA uses a conservative cumulative Shannon-reward bound from
zero interference, the radio's 1 m minimum loss, the minimum STA demand, and
the actual episode length. SR uses its highest table PHY rate times episode
length. Xi matrices and the learning-performance expression are unchanged.

Bounds apply to the initial reward and each OU transition, evaluated in log
space before converting to ordinary rewards. Each prediction records how many
forecasts/episodes hit a limit, which episodes, the client and time, the input
features and original log OU parameters. The notebook displays counts, exports
`prediction_reward_limits.csv`, and retains details in prediction and figure
pickle files. Normal calibration remains strict and unbounded. Set the switch
to False to restore strict TEST forecasts.
