# Experiment 7: model-free threshold selection

Open `Model_free_heuristic.ipynb` and run the cells in order. No experiment was executed while preparing this notebook.

## Controls and inputs

The first code cell contains `TEST`, the scenario count, simulation and candidate-evaluation repetitions, independent run count, checkpoint count, candidate sample size, reference Sobol count, duration, `AP_PROP`, and seed. Paper defaults use 20 scenarios, 20 phases per scenario/algorithm, 20 evaluation realizations per candidate/scenario and 20 independent runs. The 20 displayed checkpoints summarize chronological event progress; they are not 20 individual class-arm pulls.

`simulation_parameters.json` is the physical input. It matches the current Experiment 6 setup: alpha_4=5 s, alpha_5=40 s, duration 2000 s, Python ns3-matched radio, and all RAPSOVA classes and four SR channels. The four alpha pairs are (0.1,0.1), (0.1,10), (10,0.1), and (10,10). Deterministic scenario seeds match Experiment 6 when the seed, physical settings and scenario count match. Generation retains only the latest scenario on disk; the current ensemble stays in memory.

`AP_PROP=0.5` samples training APs independently on each generated channel. Other APs use -81 dBm. Reported overhead is RAPSOVA + SR/AP_PROP. Zero participation is supported and has zero SR overhead.

## Normal and TEST modes

- `TEST=False`: `Simulate(protocol='online_policy')` trains actual RAPSOVA and SR policies. No Xi matrices or Bayesian-optimization dependencies are required.
- `TEST=True`: `Predict(protocol='online_policy')` uses `Experiment 5/TEST_Xi_matrices.json`, without regression noise. Existing physical TEST forecast limits apply, and their audit records are saved. Predictions replay class reward dynamics; they do not simulate learned association or CCA actions.

Both modes use the project's current positive-exponent mean learning-performance metric. Objectives for minimization are (total upload bytes, negative pooled mean learning performance). Only the optimization coordinate is negated.

## Algorithms and timing

Compare Scalarized UCB, Scalarized KG and Pareto UCB. Arms are the existing normalized grid [0, .25, .5, .75, 1], mapped to [0,60*n*m] for RAPSOVA and [0,10] for SR. Scalarized algorithms and RTS use the paper's 20 positive directions (cos(p*pi/42), sin(p*pi/42)). Pareto UCB uses the empirical version of [Drugan and Nowe (2013), Section IV](https://ai.vub.ac.be/sites/default/files/MO_MAB_IJCNN_Accepted_v2.pdf), with K bounding the unknown Pareto-set size.

Each class has its own bandit. Feedback pairs the preceding arm's upload bytes with the learning response at the next event. Fixed payload bounds scale the overhead coordinate for bandit decisions only. The learning score is unchanged. The scalarization ideal point follows observed costs so positive-exponent learning scores are not clipped away.

Per-phase horizons are max(1, ceil(mean triggering count)) across the scenario ensemble. All remaining events use the class maximum threshold; the network still runs for the complete duration. Bandit statistics carry across repeated phases within one outer run, allowing initialization to finish. Pending feedback and per-phase threshold counters reset between scenarios. Independent outer runs start fresh. A final arm receives feedback only if the next event exists in the same phase.

## Candidate sets and baselines

At each checkpoint, fixed Sobol draws sample tuples from the current recommended arm sets. This is a controllable approximation of their Cartesian product, not exhaustive enumeration. Unobserved classes explicitly use their maximum threshold. No missing metric is replaced by an artificial positive value.

The constant-threshold variant restricts the recommended candidate set to one repeated arm per class for its complete class horizon. It shares the online learning histories with the sequence variant; it is a restriction of recommended solutions, not a separate constant-policy training algorithm. The always-upload baseline bypasses RAPSOVA's upload gate and accepts all eligible SR updates for the entire duration, including beyond the finite search horizon.

Candidate realizations are averaged before RTS scalarization. The reference is fixed at 1.1 times the highest observed positive overhead and learning score. Compatible, measured all-class Experiment 5 results are reused; an optional `REFERENCE_FILE` can point to an Experiment 6 `reference.pkl` for exactly shared geometry. Otherwise a separate Sobol batch is computed using the selected mode. A reference from TEST is not automatically reused for normal mode. No failed realization is discarded from an average.

## Outputs and resumption

`Results/model_free/{TEST|normal}/<setup-id>/` stores complete results, candidate realizations, fixed reference data and the latest resumable bandit state. No cache contains full scenario objects. Source/settings identities distinguish incompatible runs. Figure cells use the completed result's recorded settings and do not re-read the simulation JSON.

`figure_7_1` through `figure_7_4` compare recommended sequences; `figure_7_5` through `figure_7_8` compare constant-threshold recommendations and always upload. `figure_7_9` and `figure_7_10` combine those groups into horizontal four-panel figures. Dictionaries are exported as matching pickle files, and plotting cells save matching PDFs in Experiment 7.

Each plot cell contains its entire style. Individual panels are square. Combined figures use 20.8 by 5.3 inches, a shared top legend, bottom panel labels, and tight PDF bounds that include the legend. Bands are 95% t confidence intervals across independent runs.

The previous notebook and parameter JSON are preserved under `Results/Archive/`.
