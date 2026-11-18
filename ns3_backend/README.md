# ns-3 Wi-Fi 7 experiment backend

The first code cell of `Experiment 1/Experiment_1.ipynb` selects training and
evaluation independently:

```python
TRAINING_BACKEND = "python"
EVALUATION_BACKEND = "ns3"
```

Either variable accepts `"python"` or `"ns3"`. These notebook choices override
the JSON's `radio_backend` setting; the remaining parameters still come from JSON.
The defaults train in the original analytical simulator, then evaluate the
frozen QDB policies and max-RSSI in ns-3 over the shared 10-second test network.
There is no automatic analytical-radio fallback. To change only evaluation,
rerun the selector cell, frozen-QDB evaluation, and the following metric/plot
cells; generation and training need not run again. Training caches depend on the
training backend, not the evaluation choice.

Frozen inference uses the same state units/order and action encoding in both
backends. No fine-tuning occurs; the results measure transfer to a different radio
model. Shannon-throughput and Jain-fairness formulas remain unchanged. ns-3
supplies radio observations and actual delivered packet bytes for goodput.

**Validation status:** the worker compiled successfully on Ubuntu under WSL with
ns-3.45. Its 1.1-second packet smoke check passed exact response timing, payload
delivery, measured SINR, mobility replay, AP off/on and reassociation. The Python
adapter and setup helpers also have offline contract tests. This validates the
integration mechanics; it is not a scientific validation of the full experiment.
No full experiment was run as part of this change. Automated setup repeats the
native smoke check before configuring another installation.

## Install and build

### From the notebook

Run the imports and backend setup cells before parameter loading. Setup returns
immediately for Python training. If only evaluation uses ns-3, its setup is
deferred until you run the frozen-QDB evaluation cell. The helper skips
installation if the configured worker passes its version/source check. Otherwise it runs the
Windows setup helper, streams build output in the notebook, and keeps a complete
log under `tmp/ns3-setup/`. A successful build updates the JSON; the next cell
reads those settings without restarting the kernel. Set `NS3_FORCE_REBUILD=True`
only when a rebuild is needed. The cell never starts the experiment or training.

If Windows needs a restart or the build fails, the cell shows the underlying
error and log path. A Windows restart cannot be replaced by notebook execution.

### Automated Windows setup

From the project directory, after Windows has restarted following WSL feature
installation, run:

```powershell
.\.venv\Scripts\python.exe ns3_backend\setup_windows.py
```

This installs Ubuntu if it is missing, installs compiler dependencies, builds
ns-3.45 with two compiler jobs, and runs a handcrafted 1.1-second packet smoke
check. It then fills in `ns3.command` in the Experiment 1 JSON automatically.
No scenario generation, experiment training, or notebook execution is performed.
Configuration is changed only after the smoke check succeeds. Rerunning the
command reuses the source/build directory. Use `--jobs 4` to increase build
parallelism or `--distribution NAME` to choose an existing Ubuntu distribution.

The build runs under a dedicated unprivileged Linux account `limns3` in
`/home/limns3/ns-3.45`; package installation alone runs as Linux root. The worker
launcher supplies the ns-3 shared-library path. After successful setup, restart
the notebook kernel and run from the parameter cell.

If WSL itself is absent, install it first from an Administrator PowerShell:
`wsl --install -d Ubuntu --no-launch --web-download`. The provided
`enable_wsl.ps1` can enable its optional Windows features without automatically
restarting the computer. Restart Windows when the installer requests it.

### Manual Linux/WSL setup

Use a Linux machine or WSL2 with Ubuntu. On Windows, installing WSL is a separate
administrator operation (`wsl --install -d Ubuntu`) and can require a restart.
Inside Ubuntu:

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build python3 git
git clone --branch ns-3.45 --depth 1 https://github.com/nsnam/ns-3-dev-git.git ~/ns-3.45
python3 '/mnt/c/Users/Mohamed2/Documents/Less is More/Code/ns3_backend/build.py' ~/ns-3.45
find ~/ns-3.45/build/scratch/lim-wifi7 -type f -executable
```

Use the exact executable path printed by `find`. In the experiment JSON, set
`ns3.command` to an argument array, for example:

```json
["wsl", "-d", "Ubuntu", "--", "/home/YOUR_LINUX_USER/ns-3.45/build/scratch/lim-wifi7/ns3.45-lim-wifi7-optimized"]
```

For a native Linux notebook use `["/absolute/path/to/the/worker"]`. Do not put
shell quoting inside array elements. The worker communicates through stdin/stdout;
the Windows notebook can keep using its current Python/PyTorch environment.
If launching the executable directly cannot locate ns-3 shared libraries, use
`python3 /path/to/project/ns3_backend/launch.py /path/to/ns-3.45` as the command.

`build.py` checks the exact release, backs up changed ns-3 files as
`*.lim-original`, and installs two small hooks: attempted payload reception
signal/noise (including decoding failures), and explicit reassociation through
the existing MAC handshake. It also corrects seven ns-3.45 command-line argument
declarations that Python 3.14 rejects, preserving their subcommand defaults.
Patches are idempotent and reject unexpected source
content. The build does not run a scenario. Rebuild after changing the worker;
the notebook rejects an executable whose embedded source hash differs.

After setup, restart the notebook kernel and execute from the top. It retains
the existing scenario cache and progress bars. Training caches incorporate the
backend, reward mode, runtime identity, and adapter sources, so analytical results
cannot silently masquerade as packet results.

## Physical and traffic model

### Fast Python radio calibration

Experiment 1 enables `"python_radio_model": "ns3_matched"` in its JSON. Python
training and analytical evaluation read `ns3.reference_loss_db`,
`ns3.path_loss_exponent`, and `ns3.noise_figure_db` from that same file, without
requiring a worker. The matched mode uses a 1 m reference distance, constant
reference loss below 1 m, and -174 dBm/Hz thermal noise plus the receiver noise
figure. State observations and max-RSSI use the same configured propagation.
This removes the old missing free-space reference-loss term and noise-figure
offset; it does not reproduce instantaneous interference or contention.

The existing reward, load-shared Shannon-throughput and Jain-fairness formulas
remain unchanged. Reward magnitudes change with the calibrated radio, so the
notebook now autoscales these reward plots. Fresh training is required; old
weights are not transformed. Training cache signatures detect the change,
while compatible physical scenarios can be reused. Setting the mode to
`"legacy"` restores the original Python radio. Other experiments that omit
this setting retain legacy behavior.

Native calibration on 2026-10-01 tested one AP/STA pair on each of channels
38, 46, 151, 159 at 0, 0.5, 1, 5, 10, 25 and 50 m. At nonzero distances, the
matched Python values differed from the sampled packet SINR by 0.0475 dB and
matched the worker's interference-free estimates to floating-point precision.
At distances >= 1 m the old Python values exceeded the worker estimates by
28.03--28.99 dB. This is an isolated-link check, not evidence of equal SINR in
networks with competing transmissions.

An exact-zero-distance edge case is recorded separately: ns-3.45's
`MultiModelSpectrumChannel::StartRx` skips propagation loss at identical
positions, whereas the candidate estimator applies the reference loss.
The packet/estimate discrepancy there is about 46.70 dB. The calibration keeps
these rows and reports both all-distance and nonzero-distance errors; it does
not silently discard them or change device placement.

Reproduce the short check with `python -m ns3_backend.radio_check`. It writes
`Experiment 1/results/radio_calibration/comparison.csv` and `comparison.json`.
It does not generate project scenarios, train agents, or run the full experiment.

### Packet environment

- Pinned ns-3.45, **single-link 802.11be**, 5 GHz, one radio per device, common
  20/40/80/160 MHz width. MLO and explicit OFDMA scheduling are not implemented.
- `SpectrumWifiPhy`, ns-3 MAC contention/retries/association, and a shared
  log-distance propagation model. Defaults: exponent 2, reference loss 46.75 dB
  at 1 m, receiver noise figure 7 dB, fixed EHT MCS 4. These are explicit JSON
  settings; the physical model differs from the old analytical SNR model.
- Fixed Wi-Fi CCA sensitivity **−82 dBm** and energy detection **−62 dBm**.
  These are different tests, not competing values for the same setting. No SR
  agent trains in Experiment 1. Experiment 2 adds live SR control through the
  `CCA` worker command, changing Wi-Fi sensitivity while keeping energy detection
  separate. It supports concurrent RAPSOVA/SR training and frozen evaluation.
  Experiment 3 uses the same worker with all RAPSOVA classes and all four SR
  channels in one session. Its notebook passes its own JSON to backend setup.
- Offered traffic replays recorded per-STA required rates, held between base
  grid instants. Each rate is total UL+DL demand, split by `downlink_fraction`
  (default 0.5). The worker submits 1200-byte payloads on an independent 1 ms
  traffic clock, with bounded application queues. Arrival/departure and rate
  changes therefore have sub-millisecond traffic discretization error.
- Payloads use Wi-Fi NetDevice frames directly; this is link-layer delivered
  payload goodput, **not a UDP/IP application measurement**. ACKs, contention,
  retries, aggregation and MAC queues are ns-3 behavior. Offered minus delivered
  includes queued, dropped and in-flight traffic; it is not a queue measurement.

## Replay and clocks

The existing scenario dictionary, AP activity intervals, STA lifetimes, cluster
membership and response schedules are retained. Mobility replays the exact
piecewise-constant position jumps already saved by `GridMobility`; it does not
interpolate between them. A versioned `ns3_demand_history` is added and saved
atomically. One per-STA random stream generates this exogenous history. Changing
the learner seed does not resample a saved demand history.

RAPSOVA still decides every `time_step + m**n/4000` seconds. For (5, 3) with
`time_step=0.01`, this is **0.07075 s**, represented as 70,750,000 ns. Max-RSSI
decides every base time step. Both policies observe one common pre-action
snapshot at each boundary. ns-3 executes packet events internally between these
boundaries; association commands initiate real handshakes and are not instant
connections. Python node association histories record observed associations at
control boundaries, not exact handshake timestamps.

On requested handovers and native disassociation, the worker discards the STA's
queued MAC frames, which still contain the previous BSSID. In ns-3.45, switching
channel clears peer capabilities while these queues otherwise survive, causing
`EHT Capabilities element not received` when an old frame reaches aggregation.
Application queues remain available for the new association; discarded MAC
frames are not counted as delivered. Wi-Fi 7, aggregation, MCS and CCA settings
remain enabled and unchanged.

The native regression uses two APs and two STAs with saturated queues, covering
15 handovers per STA on both shared and different channels. It runs no learner:

```powershell
.venv/Scripts/python.exe -m ns3_backend.handover_check
```

After rebuilding this fix, an existing notebook kernel can rerun its evaluation
cell using the already-trained models. A training rerun is unnecessary.

A reward is finalized at the next response boundary, before choosing its next
action. Thus N scheduled decision instants produce at most N−1 completed
training transitions. The final action is still issued, but no future reward is
invented for it. A 100-step episode requires 101 decision instants. Upload times
remain unchanged; incomplete episodes do not enter `Q_local`. Histories expose
completed interactions, action times, pending transitions and the unmeasured
final action. The strict gate remains `Q_local - Q_global > THRESHOLD`, using the
existing QDB update implementation.

## Observations, reward and metrics

A packet trace cannot measure every candidate AP–STA link at every instant.
Each snapshot therefore records:

1. The latest attempted AP-to-STA payload reception SINR, if no older than
   `measurement_max_age_s` (default 0.1 s), including payload decoding failures.
2. Otherwise, an explicitly marked candidate estimate using the **same ns-3
   propagation model**, thermal noise and currently transmitting cochannel
   devices. This instantaneous estimate is not a decoded packet measurement;
   it does not model adjacent-channel interference as fully as SpectrumWifiPhy.

The matrix is AP-major/STA-minor. Fields include `measured`, sample timestamp,
sample count and the separate estimate. Frozen evaluation saves measurement
masks. Early/preamble failures contribute to PHY drop counts but do not provide
payload SINR samples. Measurement coverage should be inspected alongside results.

The approved, separately named training reward `shannon_demand_load_v1` is

```
sum_s [ B*log2(1 + SINR_linear(s)) / (smoothed_demand(s)*ln(AP_load(s)+1)) ]
```

Unassociated STAs contribute zero. The existing beta smoothing is unchanged.
The original Python training reward remains unchanged.

The agreed evaluation formulas remain unchanged:

- Shannon throughput: selected link capacity divided by its AP's associated
  STA count, averaged across STAs and then equally across observation instants.
- Fairness: Jain index of AP sums of **raw required rates**, including idle APs;
  average across the same observation instants. The toy is one target cluster.
- Delivered throughput: payload byte-counter increments from this same live
  packet run, divided by the full 10 s window and the number of STAs.
- Upload overhead and learning performance retain the existing paper formulas.

Each frozen policy gets a fresh packet simulation of the same saved geometry,
mobility, activity, demands and seed. Handshakes/startup are included in the
measurement window; there is no hidden warm-up. Only committed QDB weights are
loaded. Optimizers and replay do not run during evaluation. Packet random draws
can diverge after policies take different actions, even with identical seeds.
No improvement over max-RSSI is assumed or imposed.

Official implementation reference: [ns-3.45 source](https://github.com/nsnam/ns-3-dev-git/tree/ns-3.45).
