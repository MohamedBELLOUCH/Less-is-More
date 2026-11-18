# Spatial reuse (SR) demo

The notebook itself is self-contained: all mobility, node, radio, learning,
federation, and evaluation code is embedded in visible code cells. You can copy
just `SR_toy_experiments.ipynb` anywhere and run it after installing its Python
dependencies. The separate Python files in this folder are also included for
browsing and reuse. Scenarios are generated in memory; no external datasets or
checkpoints are needed.

Use Python 3.10 or newer. From this folder, create an environment and install the
dependencies:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r requirements.txt
python -m jupyterlab SR_toy_experiments.ipynb
```

Select the environment's Python kernel and run all cells in order. The default
device is CPU. The notebook retains 1,000 training sweeps for each of three
configurations; runtime depends on hardware. For a quick execution check, change
`NUM_EPISODES` to `10` and `PROBE_EVERY` to `5` in the configuration cell. These
short runs check execution, not learning convergence.

If you copy only the notebook, install its dependencies with:

```sh
python -m pip install numpy torch tqdm pandas matplotlib jupyterlab ipykernel
```

The `%%sr_module` cells execute their full, visible source as in-memory modules.
This preserves the original module namespaces and learning behavior without
loading the accompanying Python files. Start with a fresh kernel and run from
the top. All original project files remain unchanged; the demo copies retain
the implementation, with SR-only parameters and descriptions.

The notebook generates one seeded scenario with three APs and five mobile STAs.
It diagnoses the CCA action grid, trains per-AP instantaneous-learning agents
using DQA by default (DQN is also selectable), and compares local learning with
federation every 100 or 500 physical slots. Frozen models are evaluated on the
same future trace against max-RSSI association with fixed CCA. Plots show training
rewards, diagnostic policy throughput, and final throughput comparisons.

The final fairness comparison follows Bardou, Begin and Busson, "Improving the
Spatial Reuse in IEEE 802.11ax WLANs: A Multi-Armed Bandit Approach" (MSWiM 2021,
Figure 7): Jain's index over individual STA throughputs. It uses each STA's mean
delivered uplink + downlink throughput over the same frozen evaluation window,
including unserved STAs. The index is computed after averaging each STA's rate
over time. If every STA has zero throughput, it is undefined and displayed as N/A.
The fairness cells can reuse an existing `comparison` without rerunning training
or inference. Both the embedded notebook source and reusable modules include it.

The radio model uses log-distance received power and SINR-to-PHY-rate thresholds.
A randomized access rule and fluid traffic queues approximate channel contention;
backoff, collisions, ACKs, and protocol overhead are omitted. Federation averages
AP models equally and consumes no simulated airtime. This is a toy simulation.

Files:

- `SR_toy_experiments.ipynb`: all implementation code, configuration, experiments,
  tables, and plots.
- `spatial_reuse_dqn/`: agents, networks, replay, federation, radio environment,
  training, evaluation, and diagnostics.
- `nodes.py` and `mobility.py`: AP/STA objects and mobility generation.
- `simulation_parameters.py`: physical and mobility defaults for this demo.
- `requirements.txt`: runtime and notebook dependencies.
