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
| [5](<Experiment 5/README.md>) | `Experiment_5` | Paper calibration grid, paired 200-second real/Xi comparisons, and four RMSPE figures |
| [6](<Experiment 6/Model_based_heuristic.ipynb>) | `Model_based_heuristic` | Horizon selection and model-based MORBO/qNParEGO |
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

Experiments 1–3 also support the optional Wi-Fi 7 packet backend. Follow [ns3_backend/README.md](ns3_backend/README.md) for WSL/Linux prerequisites and the pinned worker build. Python-only experiments do not require ns-3.

## Shared code and saved data

- `src/`: scenarios, WLAN physics, DQN/DQA/AQL, QDB, and training/evaluation.
- `src/experiment_pipeline/`: the four public execution stages and common orchestration.
- `src/experiment_analysis/`: shared experiment runners, metrics, scenario caching, and plots.
- `src/spatial_reuse_dqn/`: instantaneous-learning SR agents, federation, scheduling, and the slotted radio model.
- `src/model_calibration/`: calibration, Xi prediction, diagnostics, and BO adapters.
- `src/model_free/`: per-class bandits and RTS evaluation.
- `third_party/`: vendored MORBO and Cosmic Octopi algorithms with their licenses; no separate Cosmic Octopi checkout is required.
- `tests/`: regression tests and small synthetic fixtures. [Metric contracts](docs/model_contracts.md) document the preserved formulas.

Scenarios, training snapshots, figures, and caches stay in each experiment's `Scenario/`, `Results/`, or `results/` directory, or in the root `scenarios/` and `results/` directories. These data are versioned with the project. Binary scenarios, model checkpoints, figure dictionaries, and NumPy archives use Git LFS; JSON, CSV, and figure PDFs are stored directly in Git. Cache signatures include settings and source code: incompatible results are retained but are not silently reused.

Install Git LFS before cloning. For an existing clone, download the saved data with:

```sh
git lfs install
git lfs pull
```

The saved data occupy approximately 22 GB; allow additional space for the local Git LFS cache. Python environments, temporary diagnostics, incomplete checkpoint writes, and credentials remain ignored.

The shared calibration registry is [Experiment 5/calibration_results.json](<Experiment 5/calibration_results.json>). Calibration notebooks export their selected Xi matrices there; Experiments 6 and 7 consume them. Follow each experiment's README for its matrix coverage and fallback policy.

Top-level Python import names such as `nodes` and `DQA_architecture` are preserved by the editable install. The small `DQLMultiMDP` and SR trace compatibility aliases allow older saved objects to load. Retired demos and original executed notebooks from the cleanup are archived locally under `results/repository_cleanup/`; they are not part of the maintained source tree.

## Checks

```sh
python -m unittest discover -s tests
```

The suite uses small fixtures, mocked backends, and short training checks. It does not execute the experiment notebooks. CUDA-only checks require a compatible GPU; native ns-3 validation has separate commands in the backend guide.
