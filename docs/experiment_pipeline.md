# The shared experimental pipeline

All seven experiments use four public execution stages:

```python
from experiment_pipeline import Generate, Simulate, Evaluate, Predict
```

Their implementation belongs in the installable `src/experiment_pipeline/`
package. Each stage has its own file. Notebooks select experiments, set controls,
and display results. The existing WLAN, controller, calibration, and optimization
modules implement the engines used by these stages.

```text
experiment_pipeline/
    __init__.py       # exports the four stages; no work on import
    generate.py       # scenarios, persistence, and evaluation layouts
    simulate.py       # training, cached single-class runs, calibration primitives
    evaluate.py       # frozen-policy network measurements
    predict.py        # Xi rewards, class objectives, and prepared replays
    _dispatch.py      # lazy, explicit protocol selection
```

## Contract and scope

This organization follows the four phases in Section VI-A2, equations 45–51,
of the supplied paper. A `protocol` selects an existing scientific procedure.
Selection is explicit: changing an input's shape does not silently change the
simulator, threshold scaling, return type, or cache policy. Each protocol keeps
its engine's arguments, numerical defaults, and return structure. An unknown
protocol raises `ValueError` before an engine starts.

The public functions share the form `Stage(input, ..., protocol=..., **options)`.
The additional arguments have the signatures listed below. The protocol keyword
is consumed by the stage; other arguments are passed to the selected engine.
This retains existing dictionaries, QDB objects, histories, checkpoints, and
diagnostic pairs without introducing a second serialization schema.

Parameters continue to come from the experiment JSON files and notebook controls.
The refactor preserves the following existing distinctions:

- Dynamic scenario duration is in seconds. Master-event prefixes, class triggers,
  SR rounds, and diagnostic `H+1` stopping rules keep their separate meanings.
- Experiment 1 retains its separate evaluation network. Experiments 2 and 3
  use native frozen evaluation on the final 10 seconds of the training timeline,
  retaining its activity, trajectories and demands, with fresh packet queues.
- Class diagnostics report `(uploaded_bytes, learning_performance)`.
  Optimization adapters negate performance for minimization. The four
  stages do not add another sign conversion.
- Experiment 4 trains 200 joint Sobol tuples, with class sequence lengths equal
  to `max(1, triggering-event count)` and thresholds in `[0,60nm]` / `[0,10]`.
  Its four plots use class total uplink overhead and shared learning performance;
  only SR overhead is divided by `AP_PROP`. Experiment 6
  retains literal `[0, 1]` thresholds; Experiment 7 retains its own scaling.
- Experiment 7 continues to learn and compare thresholds with Xi feedback. Its
  UCB/KG rollouts use `Predict`; this refactor does not replace them with physical
  policy training.
- The Xi engines accept `4 x 4` matrices. Experiment 5 supplies the fitted Sigma
  through optional `residual_covariance`; older calls retain Xi-only prediction.
  The predictors may allocate network-shaped
  tensors to count payload bytes, but perform no network training or inference.

These are preserved experimental protocols, not new defaults from the paper.
The [metric contracts](model_contracts.md) still define the scientific formulas.

All protocols average eligible exponential contributions across episodes,
candidate clients, events and classes. Both normal and TEST runs use `exp(z)`.
The lower reference follows each client's latest two nonempty
candidate visits; the upper is the current maximum candidate response.
Both modes record `positive_exponent_episode_mean_unit_v1` as their metric definition.
Plot display normalization remains separate from the raw metric.
See [the metric definition](learning_performance.md) for aggregation and history.

## Generate

| Protocol | Arguments after `Generate(` | Return value |
| --- | --- | --- |
| `scenario` (default) | `parameters, AP_placement_function=None, *, save=True, ...` | Dynamic scenario dictionary |
| `cached_scenario` | `parameters, seed, target_class, folder, *, signature_function=None` | `(scenario, saved_path)` |
| `single_channel_scenario` | `parameters, source_path, *, seed, target_class, folder` | `(scenario, saved_path)` retaining Experiment 1's deployment on one channel |
| `sampled_sr_scenario` | `parameters, source_path, *, seed, target_class, folder` | `(scenario, saved_path)` retaining generated channels and sampling SR training APs |
| `multiclass_scenario` | `parameters, source_path, *, seed, folder` | Retained deployment with expanded controller capacity and SR clients sampled per channel |
| `fixed_cluster` | `parameters, num_interactions, num_stas=3, num_aps=3, *, beta=.1, evaluation_duration=0., scenario_duration=None` | `(environment, decision_times)` |
| `evaluation_cluster` | `parameters, target_class, *, duration=10., seed=1042, fixed_cca_dbm=-82.` | Fixed-membership evaluation environment |
| `evaluation_network` | `parameters, *, duration=10., seed=1042` | Joint evaluation network with one cluster per RAPSOVA class |
| `calibration_geometry` | `parameters, n, m, alpha_1, *, rng=None` | Feasible AP/STA-region pairs |
| `calibration_cluster` | `parameters, pair, cluster_pair, field, episodes` | `(environment, decision_times)` on the class response clock |
| `scenario_batch` | `parameters_path, *, progress=True` | Experiment 7's prepared scenario groups, horizons, bounds, and provenance |
| `calibration_scenarios` | `setup, folder, *, progress=True` | Experiment 5's independently seeded scenarios with sampled SR clients |

`scenario` preserves the raw generator's global RNG behavior. `cached_scenario`
seeds Python, NumPy, and Torch when generating a new scenario, as before. Use
`save=False` for an in-memory raw scenario. Cache calls still examine the latest
saved scenario. A successful atomic save removes older objects, including
incompatible setups and seed-specific entries, leaving one scenario per cache
directory. Current multi-scenario batches remain in memory. Experiments 2 and 3 use retained
deployments. Their caches record the source hash and SR sampling settings.
`sr_ap_prop` selects a seeded sample from `sr_selected_channel` in Experiment 2
and independently within every channel in Experiments 3 and 4. Physical channel
assignments are retained. Frozen evaluation uses each trained channel's global
policy on all its APs. Only SR overhead is divided by the requested proportion.

## Simulate

Every protocol accepts `simulation_duration=None`. Omit it or use `None` to keep
the scenario's full duration; pass positive finite seconds to stop at that time
from scenario time zero. A value beyond the scenario's end is clamped to its end.
Existing event, episode and diagnostic limits still apply.

```python
trained = Simulate(scenario, target_class=(5, 3), simulation_duration=500.0)
```

The generated deployment and numerical settings are preserved. Only scheduled
events at or before the cutoff run; joint SR training ends at the last complete
radio slot. Unfinished visits, episodes and federation rounds are not reported
as completed or force-uploaded. Results record the actual `training_end_time`;
dynamic scenario results also retain `simulation_duration` and `scenario_duration`.
Fixed-policy results expose any `partial_episode_reward` separately. The
`sr_round` primitive returns `None` if its round cannot finish before the cutoff.
Threshold sequences for the full scenario retain their ordering and only the
applicable prefix is consumed.

Training caches distinguish shortened runs from full runs. Prepared multiclass
batches accept the same parameter in `prepare_training`, keeping progress totals
aligned with training. Experiments 2 and 3 expose `SIMULATION_DURATION` in the
first code cell. Their `TEST=False` default runs real simulation followed by
frozen evaluation. `TEST=True` selects Xi predictions without regression noise,
skips backend setup and evaluation, and uses zero throughput/fairness placeholders
in the figure dictionaries.

| Protocol | Primary inputs | Output / engine |
| --- | --- | --- |
| `single_class` (default) | `scenario, target_class=(5, 3), threshold=..., threshold_sequence=..., ...` | Real training dictionary, committed QDB, histories; `single_class.simulate_single_mdp_class` |
| `single_class_cached` | `scenario, threshold, parameters_loader=..., project_root=..., ...` | Experiment 1's complete cached training result, including provenance |
| `coexistence` | `scenario, target, rapsova_threshold, sr_threshold, folder=..., ...` | Joint RAPSOVA/SR training result; `coexistence.run_arm` |
| `multiclass` | `prepared_batch, thresholds, folder=..., sr_options=..., ...` | Per-class metrics, summed overhead and pooled mean performance plus committed models; `multiclass.run_configuration` |
| `multiclass_sequences` | `prepared_sequence_batch, sequences, folder=..., sr_options=..., ...` | Real joint training; compact per-class metrics and applied-threshold audit, cached after each completed run |
| `rapsova_diagnostic` | `scenario, calibration, threshold=0., threshold_sequence=..., ...` | Metric pair, or full dictionary with `return_details=True` |
| `sr_diagnostic` | `scenario, sequence, ...` | Metric pair, or full dictionary with `return_details=True` |
| `collaboration` | `scenario, threshold_sequences=..., ...` | Existing low-level collaboration diagnostics tuple |
| `fixed_policy` | `environment, parameters, agent_class, initial_parameters, epsilon, episodes, steps_per_episode, decision_times, seed=..., ...` | Rewards, before/after parameters and epsilon; shared by calibration and transfer |
| `sr_round` | `branch, round_index` | One completed SR calibration round |
| `transfer` | `parameters, target_class=(5, 3), ...` | Repeated layout-transfer diagnostic results |

Calibration and transfer share the `fixed_policy` trainer, including the ns-3
adapter. Calibration keeps its freshly generated environment; transfer copies
the shared layout for each branch. Their original seeded contexts remain with
the callers. Threshold schedules, strict upload gates, simultaneous-event
batching, and fallback thresholds remain engine responsibilities.

## Evaluate

| Protocol | Primary inputs | Measurement |
| --- | --- | --- |
| `single_class` (default) | `training_result, environment, duration=..., seed=..., ...` | Frozen target-class policy with preserved backend provenance |
| `coexistence` | `training_result, environment, parameters, ...` | Frozen joint RAPSOVA/SR policy |
| `coexistence_tail` | `training_result, scenario, parameters, *, duration=10., seed=1042, progress=True` | Frozen joint or standalone policies on the original deployment's final window |
| `multiclass` | `training_result, network, parameters, ...` | Joint frozen multiclass policy |
| `multiclass_tail` | `training_result, scenario, parameters, *, duration=10., seed=1042, progress=True` | All committed RAPSOVA and channel policies on the original deployment's final window |
| `network` | `scenario, qdb, initial_nodes=..., ...` | Existing scenario-window policy comparison |
| `max_rssi` | `environment, evaluation_times, ...` | Max-RSSI baseline |
| `packet_policy` | `environment, parameters, qdb=None, ...` | ns-3 frozen policy / baseline |
| `delivered_throughput` | `environment, measurements, parameters, ...` | Existing slotted-radio delivery replay |

Evaluation copies the shared physical inputs as required by its engine. It does
not optimize agents, insert replay transitions, or upload updates. Shannon
throughput, delivered throughput, and AP-demand fairness keep their existing
definitions and output keys.

The `coexistence_tail` and `multiclass_tail` protocols end their evaluation window
at `training_end_time` in the original deployment. A 500-second training run uses
490-500 seconds for a 10-second evaluation, with the original activity, positions
and demands. The trained prefix must be at least as long as this evaluation window.

## Predict

`Predict(..., simulation_duration=None)` follows the same physical-time cutoff
as `Simulate`. Omit it or use `None` for the full available scenario; positive
finite seconds limit prediction from time zero, with longer requests clamped
to the scenario end. Existing class-event horizons still apply. For example:

```python
predicted = Predict(scenario, MDP_CLASS, Xi, sequence,
                    simulation_duration=500.0)
```

RAPSOVA uses the retained decision events. SR uses complete slots up to the
cutoff and only commits complete aggregation rounds. No terminal upload or
bandit feedback is invented. Full threshold sequences are consumed in order
only through the retained events. The same seed gives the same reward prefix;
the saved scenario, parameters and Xi matrices are not modified.

Prepared `SurrogateObjective` and `XiEnvironment` objects accept the limit in
their constructors and calls. `for_duration(seconds)` reuses a prepared view
for that limit without changing the original object's full-duration behavior.
`XiOracle`, `train_bandits`, `run_model_based` and `compare_rts` accept the same
keyword and separate persistent results by duration. Existing notebooks retain
their current defaults unless the keyword is supplied.

The low-level `rewards` protocol receives Xi and an episode count, with no
scenario clock. To limit it in seconds, also supply `episode_end_times`: one
physical end time per episode. It returns only episodes completed by the
deadline, including an empty curve if none has completed. Without a limit,
existing episode-based calls are unchanged.

| Protocol | Primary inputs | Return value |
| --- | --- | --- |
| `class` (default) | `scenario, MDP_class, Xi, sequence, ...` | One class's `(uploaded_bytes, learning_performance)` |
| `rapsova` | `scenario, calibration, threshold=0., threshold_sequence=..., ...` | Full RAPSOVA diagnostic interface, including callbacks and optional details |
| `sr` | `scenario, Xi, sequence, trace=..., ...` | Full SR diagnostic interface, including callbacks and optional details |
| `rewards` | `Xi, features, episode_count, n_paths=..., seed=...` | OU paths and summary statistics |
| `objective` | `prepared_predictor, threshold_sequences, Xi_matrices` | Summed multiclass uploaded bytes and pooled mean learning performance |
| `coexistence` | `prepared_inputs, rapsova_threshold, sr_threshold` | Experiment 2 Xi metrics without regression noise; `None` disables a framework |
| `multiclass` | `prepared_inputs, thresholds` | Experiment 3 Xi metrics for all RAPSOVA/SR classes without regression noise |
| `online_policy` | `prepared_predictor, policy, matrices, ...` | Adaptive Xi replay feedback and failures |

For `class`, a tuple/list identifies a RAPSOVA `(STAs, APs)` class; a channel
identifier selects SR. Literal thresholds are the default. Use
`normalized=True, threshold_scaling=...` for explicit conversion exactly once.
SR inputs must contain only the requested channel and the matching trace.

Class, diagnostic and reward predictions accept optional
`residual_covariance=Sigma`. This draws one Gaussian residual in the four target
coordinates (three log-OU parameters and the initial reward) per local visit/SR
forecast segment before simulating its OU rewards.
Experiment 5 uses this option; omitting it preserves the existing Xi-only model.

`SurrogateObjective.__call__` and `XiEnvironment.train_policy` remain compatible
interfaces and delegate to `Predict`. They reuse prepared schedules/activity
traces. `Predict` preserves common random numbers, callback order, and failure
reporting; it does not redraw scenarios or run calibration.

## Example and experiment map

Use the existing experiment variables; this example introduces no new settings:

```python
scenario, path = Generate(
    simulation_params, SEED, TARGET_MDP_CLASS, SCENARIO_DIR,
    protocol='cached_scenario',
)
trained = Simulate(
    scenario, TARGET_MDP_CLASS, threshold=THRESHOLD_1,
    seed=SEED, progress=True,
)
evaluation_environment = Generate(
    evaluation_params, TARGET_MDP_CLASS, protocol='evaluation_cluster',
    duration=EVALUATION_DURATION, seed=EVALUATION_SEED,
)
measured = Evaluate(
    trained, evaluation_environment,
    duration=EVALUATION_DURATION, seed=EVALUATION_SEED,
)
predicted = Predict(
    diagnostic_scenario, MDP_CLASS, Xi, sequence,
    seed=PREDICTION_SEED,
)
```

| Experiment | Execution through the shared stages |
| --- | --- |
| 1 | Cached generation, cached single-class simulation, fixed evaluation layout and frozen evaluation; transfer uses shared generation/training |
| 2 | Retained channels, sampled channel-38 SR training, final-window native evaluation with global SR inference on all channel-38 APs |
| 3 | Retained deployment with expanded capacity, five joint threshold configurations, per-channel SR sampling, final-window native evaluation |
| 4 | Retained deployment shared with Experiment 3, per-channel SR sampling, 200 real joint sequence runs and four class plots; no separate frozen evaluation or prediction |
| 5 | `Experiment_5.ipynb`: 16 calibration pairs, 5 scenarios, 5 Sobol tuples and 5 real/predicted repetitions, with 200-second comparisons and four RMSPE figures |
| 6 | Cached generation and prepared multiclass prediction inside MORBO/qNParEGO |
| 7 | Scenario-batch generation; Xi bandit and held-out replays delegate to `Predict` through `XiEnvironment` |

The package is declared in `pyproject.toml`. Notebook source-path discovery and
editable installation both support it. Imports start no experiment and do not
launch ns-3. Existing engine names remain available for tests and saved code.
`project_paths.source_files` includes the new package in training, calibration,
prediction, and optimization fingerprints; source changes invalidate affected
results without deleting earlier artifacts. Saved data and PDFs remain historical
until the user reruns the experiments; affected notebook outputs are cleared when
the metric definition changes.

## Validation

```sh
python -m unittest discover -s tests
```

Tests cover the stages' real upload/reward paths, threshold scaling, independent
evaluation, import behavior, notebook wiring, and cache fingerprints alongside
the existing physical/learning/metric regression suite. Native ns-3 execution
still has its separate backend checks in `ns3_backend/README.md`.

`AP_PROP` accepts `[0, 1]`. Zero disables SR learners, uploads and surrogate events during the current run. SR-enabled network evaluations reuse the newest compatible trained channel-38 policy from `cache/SR/channel_38`; fixed-CCA baselines remain fixed. SR training overhead stays zero. If no suitable model exists, evaluation asks for SR training in any notebook first.
