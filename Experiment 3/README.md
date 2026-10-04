# Experiment 3: all frameworks, all MDP classes, one threshold

Open `Experiment_3.ipynb`. All simulation settings are in this folder's
`simulation_parameters.json`, reread by the notebook. The defaults retain
Experiment 2's physical parameters and 1000-second duration, with capacity raised
to (8 STAs, 3 APs) and all four channels restored: 38, 46, 151 and 159.
Both learners use CPU. Training defaults to Python and frozen evaluation to
ns-3; the two selectors are independent. No generation or experiment was run
when these files were created.

All manageable RAPSOVA classes train jointly with the four SR channel classes.
RAPSOVA response intervals, SR slots, federation cadence and the approved
Shannon training reward are retained. The four radars isolate (3,3) DQN,
(5,3) DQA, (8,3) AQL, and the first SR channel. Low means zero; high means
15*n*m for each RAPSOVA class or 10 for each SR class. Each radar compares the
four isolated-low/high versus others-low/high combinations. Identical all-low
and all-high configurations are reused: ten unique runs cover sixteen curves.

The physical scenario is timestamp-cached under `Scenario/`. Each training
configuration caches its histories, QDB and all four committed SR models.
One shared fingerprint avoids hashing the same scenario ten times. Simple
iteration bars show progress. The training cell checks coverage in the selected
prefix: increase duration or adjust arrivals if any required class is absent.
Scenario coverage is a diagnostic, not a new occurrence-based stopping rule.

All five radar metrics cover the whole network:

- Overhead and learning performance sum all 14 RAPSOVA and four SR classes,
  retaining per-class reward normalization and the existing upload accounting.
- Shannon throughput averages the existing AP-load-shared link capacity over
  all STAs and then over measurement instants.
- Fairness computes AP-demand Jain indices within each cluster, averages across
  clusters equally, then across instants.
- Delivered throughput averages UL+DL payload Mbps across all STAs over 10 s.

Every trained configuration is evaluated on the same fresh, always-active
network, containing one fixed-membership cluster per RAPSOVA class: 70 mobile
STAs and 35 APs. AP channels are balanced across the four SR classes. This
controlled test guarantees representation of every class. All clusters coexist
in the same area and radio session; inter-cluster interference is included.
Mobility rectangles and trajectories use the existing toy factory. Training
continues to use dynamic arrivals, departures, AP activity and clustering.

Only committed frozen QDB/channel models act during evaluation. Native evaluation
uses live ns-3 SINR and delivered-payload counters; optional Python evaluation
uses the lightweight slotted approximation. No standalone baselines are rerun.
One normalization across all ten runs makes all four radars comparable; raw
metrics and per-class components are also saved. The final cell exports models,
the evaluation network, traces, tables and PNG/PDF plots.
