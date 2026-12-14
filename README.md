# Less is More

RAPSOVA load balancing, federated spatial reuse, model calibration, and threshold optimization for Wi-Fi networks. The seven experiment folders are the entry points; shared implementations live in `src/`.

All experiments use the four shared stages `Generate`, `Simulate`, `Evaluate`, and
`Predict`, exported by `experiment_pipeline`. Each stage lives in its own file in
`src/experiment_pipeline/`. The [pipeline guide](docs/experiment_pipeline.md)
documents their inputs, outputs, preserved protocols, and use in each experiment.

| Experiment | Notebook | Purpose |
| --- | --- | --- |
| [1](<Experiment 1/Experiment_1.ipynb>) | `Experiment_1` | One RAPSOVA class, two thresholds; frozen-model metrics and transfer diagnostics |
| [2](<Experiment 2/Experiment_2.ipynb>) | `Experiment_2` | RAPSOVA/SR coexistence for one class per framework |
| [3](<Experiment 3/Experiment_3.ipynb>) | `Experiment_3` | All classes; isolated-class versus other-class thresholds |
| [4](<Experiment 4/objective_spaces.ipynb>) | `objective_spaces` | 200 Sobol threshold tuples, real joint training, four class overhead/performance plots |
| [5](<Experiment 5/README.md>) | `Experiment_5` | Calibration grid, paired comparisons, and RMSPE figures |
| [6](<Experiment 6/Model_based_heuristic.ipynb>) | `Model_based_heuristic` | Model-based MORBO, qNParEGO and NSGA-II |
| [7](<Experiment 7/Model_free_heuristic.ipynb>) | `Model_free_heuristic` | Per-class UCB/KG bandits and common RTS hypervolume comparison |

## Setup

Use Python 3.11 or newer. From the repository root:

```sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements.txt
python -m jupyter lab
```

Select this environment as the notebook kernel. `requirements.txt` installs the local project in editable mode with the notebook and optimization dependencies defined in `pyproject.toml`. For the shared code alone, use `python -m pip install -e .`.

Run a notebook from its experiment directory or from the repository root. Each notebook locates `src/` automatically. Edit its adjacent JSON file to change the experiment setup; generation cells reread the file and reuse compatible saved scenarios. Notebook cells launch work only when executed. CPU remains the configured default; the existing optional Windows CUDA build is listed in `requirements-cuda.txt`.

Experiments 1 through 3 require the ns-3 Wi-Fi 7 worker for frozen evaluation. Follow [ns3_backend/README.md](ns3_backend/README.md) for WSL/Linux prerequisites and the pinned worker build. Python-only experiments do not require ns-3.

## Shared code and saved data

- `src/`: scenarios, WLAN physics, DQN/DQA/AQL, QDB, and training/evaluation.
- `src/experiment_pipeline/`: the four public execution stages and common orchestration.
- `src/experiment_analysis/`: shared experiment runners, metrics, scenario caching, and plots.
- `src/spatial_reuse_dqn/`: instantaneous-learning SR agents, federation, scheduling, and the slotted radio model.
- `src/model_calibration/`: calibration, Xi prediction, diagnostics, and BO adapters.
- `src/model_free/`: per-class bandits and RTS evaluation.
- `third_party/`: vendored MORBO and Cosmic Octopi algorithms with their licenses; no separate Cosmic Octopi checkout is required.
- `tests/`: regression tests and small synthetic fixtures. [Metric contracts](docs/model_contracts.md) document the preserved formulas.

## Reproducing the experiments

Restart the kernel and run the numbered notebooks from the top. Use the adjacent `simulation_parameters.json` in Experiments 1-4 and 6-7. Experiment 5 reads `paper_parameters.json`. Its other JSON files configure standalone calibration diagnostics.

The common deployment lasts 2,000 seconds and covers 300 by 300 metres. The expected AP count is 200. The default alpha vector is `[10, 2000, 1000, 10, 20, 0.1, 10]`. RAPSOVA thresholds range from zero to `15*n*m`. SR thresholds range from zero to 10, with 1,000 slots per aggregation round. All eligible APs participate when SR is enabled. Reported overhead is the observed number of uploaded bytes. Experiments 1-3 train with the ns-3-matched Python radio and evaluate frozen policies on the final ten seconds of the same deployment.

| Experiment | Standard run |
| --- | --- |
| 1 | Class (5, 3), thresholds 0 and 225, with a separate 30-run controlled transfer comparison |
| 2 | All APs on channel 38, one RAPSOVA class and one SR class |
| 3 | Generated channels, all classes, joint and single-framework comparisons |
| 4 | 20 scenarios sharing 200 Sobol threshold tuples |
| 5 | 16 breadth/depth pairs per class, 20 scenarios, 200 tuples and 20 repetitions per combination |
| 6 | Model-based search with fitted Xi and Sigma, 20 predictions per scenario and candidate |
| 7 | Model-free learning and evaluation with real simulations, 20 repetitions each |

Experiments 6 and 7 each use four alpha pairs, 20 scenarios per pair, 20 independent runs and 20 optimization steps. Repetition controls are at the top of each notebook.

Run Experiment 5 before Experiment 6. The best finite combined RMSPE determines each class's own Xi and Sigma. Experiment 5 exports a complete set to `Experiment 5/Calibration matrices/`. [Calibrate_all_MDP_classes.ipynb](<Experiment 5/Calibrate_all_MDP_classes.ipynb>) can repeat that export without retraining. Experiment 7 can generate its own reference batch.

With one network-wide arrival every 10 seconds on average and a mean sojourn of 20 seconds, some classes can go unobserved. Review the coverage tables. A metric with no nonzero references has undefined RMSPE. Missing fits prevent a complete model export. No class borrows another class's coefficients.

Existing plot data and PDFs are historical exports. Some earlier plots used illustrative data. The standard notebooks generate fresh measurements and do not read those plots as experimental inputs. [Style.ipynb](<Experiment 3/Style.ipynb>) replots a measured Figure 3.5 from the current Experiment 3 workflow. Scenario caches can be regenerated.

Install Git LFS before cloning. For an existing clone, download the saved data with:

```sh
git lfs install
git lfs pull
```

Top-level Python import names such as `nodes` and `DQA_architecture` are preserved by the editable install. The small `DQLMultiMDP` and SR trace compatibility aliases allow older saved objects to load.

## Checks

```sh
python -m unittest discover -s tests
```

The suite uses small fixtures, mocked backends, and short training checks. It does not execute the experiment notebooks. CUDA-only checks require a compatible GPU; native ns-3 validation has separate commands in the backend guide.
