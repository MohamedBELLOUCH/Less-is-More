# Experiment 4: all frameworks, all MDP classes, all thresholds

Run `objective_spaces.ipynb` from the top. The notebook is prepared for user execution.

- `TEST=False` runs joint training. `TEST=True` uses `Predict` with `../Experiment 5/TEST_Xi_matrices.json`, without regression noise, training or frozen-network evaluation.
- `TEST_BOUND_REWARDS=True` bounds TEST forecasts using the existing reward model. Per-class limit counts are displayed and saved in `prediction_reward_limits.csv`; detailed records remain in prediction caches and figure dictionaries.
- `SIMULATION_DURATION` controls the cutoff; `None` uses the full retained scenario. `AP_PROP` samples training APs within each generated channel. Zero disables SR training; other APs retain the fixed CCA threshold.
- Reuse the latest compatible scenario in `Scenario`. If needed, reuse Experiment 1's deployment when compatible; otherwise generate a new deployment using this experiment's settings, including its alpha values and duration. Only the latest scenario is retained, independently of Experiment 3's cache. All 14 RAPSOVA classes and four SR channel classes participate. Classes with no completed events report zero metrics.
- Use the same 200 Sobol tuples in both modes: the first 200 of 256 points over every class's complete threshold sequence. Each class has `max(1, triggering-event count)` coordinates. Upload bounds are `[0,60nm]` for RAPSOVA and `[0,10]` for SR.
- Plot class uplink overhead against learning performance for `(4,2)`, `(5,3)`, `(8,3)` and "Channel 38". The shared learning metric is the average positive exponential, with unit scale ([definition](../docs/learning_performance.md)). Only SR overhead is divided by `AP_PROP`; it is zero at `AP_PROP=0`.

`figure_4_1` through `figure_4_4` contain the individual panels. `figure_4_5` combines them horizontally on a 20.8 by 5.3 inch canvas, with one centered legend above and labels (a)-(d) below. Each figure has a data dictionary saved as `.pkl` and a PDF export. All styling stays inside its plotting cell. Tight export includes the raised legend and panel labels.

Completed training runs resume from `Results/sequence_training_cache`; TEST predictions resume independently from `Results/sequence_prediction_cache`. Prediction cache keys include the scenario, design, Xi matrices, settings, reward bounds and implementation. Both paths record the thresholds actually applied at each event. Figure bundles and settings are archived under `Results` with distinct training and prediction prefixes.

Changing `SIMULATION_DURATION` requires rerunning from the threshold-design cell. Changing `TEST`, `AP_PROP` or generation parameters requires rerunning from the settings cell. Compatible scenarios are reused; incompatible settings trigger generation when the scenario cell is executed. No experiment is executed by editing this notebook.

Normal channel-38 SR training publishes compatible global models to `../cache/SR/channel_38`, shared by the other notebooks. TEST does not publish trained models.
