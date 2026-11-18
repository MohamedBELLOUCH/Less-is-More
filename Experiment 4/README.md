# Experiment 4: all frameworks, all MDP classes, all thresholds

Run `objective_spaces.ipynb` from the top in a fresh kernel. Long runs are left for the user.

- Same retained deployment as Experiment 3: 2000 s, seed 42, all 14 RAPSOVA classes and four generated channels.
- `SIMULATION_DURATION=500.0`: train each tuple for the first 500 seconds; `None` uses the full retained scenario. Sequence lengths, progress bars, caches and figure data use this cutoff.
- `AP_PROP=0.5`: sample `ceil(AP_PROP × eligible APs)` per channel, with the same clients for every run. Other APs use −81 dBm.
- One scrambled Sobol design: first 200 of 256 points over all class sequences. Each class has `max(1, triggering-event count)` coordinates.
- Upload bounds: `[0,15nm]` for RAPSOVA and `[0,10]` for SR. Every tuple runs real joint training with the same seed.
- Four square scatter plots: `(4,2)` DQN, `(5,3)` DQA, `(8,3)` AQL and channel 38. Positive learning performance versus class uplink overhead; only SR overhead is divided by `AP_PROP`.
- Dictionaries and PDFs: `figure_4_1` through `figure_4_4`. Each plotting cell contains its own style and exports with tight, zero-padded bounds.

Completed runs resume from `Results/sequence_training_cache`. Caches retain per-event class metrics and applied thresholds; full model and slot histories are not needed for these figures. Stop between runs when possible; an interrupted run restarts. The retained physical scenario cache is shared with Experiment 3. Existing prediction results remain archived, but do not supply these figures.

This section reports training metrics, so no separate frozen-network evaluation is required. Keep the agreed Python `ns3_matched` radio, cutoff 32, beta 10 and Q 10000. No calibrated Xi matrices are required.

`AP_PROP=0` disables SR training; training APs keep the configured fixed CCA thresholds. SR overhead and learning performance are zero, so total overhead is RAPSOVA overhead. Rerun from the scenario cell after changing participation.

Completed channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by all notebooks. Experiment 2 and 3 network evaluations reuse the newest trained model when `AP_PROP=0`; the RAPSOVA-only baseline keeps fixed CCA. If none exists, evaluation requests SR training in any notebook first. The chosen file and digest are saved with evaluation and figure data.

After changing `SIMULATION_DURATION`, rerun from the threshold-design cell. The physical deployment is reused. Classes with no completed triggering events in the selected interval report zero metrics; this also permits `AP_PROP=0`. Figures and saved settings retain the requested duration and actual training end time.
