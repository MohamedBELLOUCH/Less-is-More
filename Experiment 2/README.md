# Experiment 2: RAPSOVA and spatial reuse

Open `Experiment_2.ipynb` and select `TRAINING_BACKEND` and `EVALUATION_BACKEND`
in the first code cell. Defaults are Python training and ns-3 Wi-Fi 7 evaluation.
The notebook checks/builds the native worker when a selected backend needs it,
using this folder's `simulation_parameters.json`.

CPU training is selected for both learners: `training_device` selects the
RAPSOVA device, and `experiment.sr_options.device` selects the SR device.
Use `"cpu"` to switch either back. CUDA requests fail clearly when CUDA is
unavailable. Device settings enter the training cache identity, but changing
them does not regenerate the physical scenario. Restart the notebook kernel
after updating the device-aware controller code, then rerun the notebook.
The simple iteration bars are unchanged; the summary table records the devices.
Radio simulation and ns-3 still execute on CPU, and frozen evaluation keeps its
existing CPU inference. Small neural networks may not benefit from CUDA.

This experiment uses RAPSOVA class (5 STAs, 3 APs), channel 38, RAPSOVA thresholds
0/200, and SR thresholds 0/10. Both active frameworks train together. Other
load-balancing classes use max-RSSI. The standalone RAPSOVA arms use fixed CCA;
the standalone SR arms use max-RSSI everywhere. Fixed Wi-Fi CCA sensitivity is
-82 dBm; native energy detection remains -62 dBm. SR controls Wi-Fi sensitivity.

Edit this folder's JSON for physical parameters, duration (currently 2000 s),
thresholds, SR aggregation frequency and agent settings. The notebook rereads
the file. Compatible physical scenarios and exact matching training runs are
cached separately. Training caches include QDB and committed SR global weights.

Four combined arms and four standalone arms train independently with progress
bars. Each frozen arm then uses the same small mobile (5,3) test network and
10-second demand/trajectory history. Only committed models are evaluated.
Evaluation uses the saved training physical parameters, plus the current JSON's
native backend settings and evaluation controls; rerun generation/training to
apply changed physical parameters to a new experiment.

The four radar plots share normalization across all eight arms and show:

- Sum of uploaded-model overhead across active frameworks (lower is better).
- Sum of learning performance across active frameworks (higher is better).
- Existing load-shared Shannon throughput per STA.
- Existing AP-demand Jain fairness.
- Delivered payload throughput per STA.

Raw values and per-framework learning/overhead components accompany the plots.
SR learning performance uses completed episodes of local rewards grouped by
aggregation round; its upload gate still uses its original mean device reward.
Python evaluation uses the lightweight slotted model; native evaluation uses
packet delivery counters from a joint live radio session. Neither guarantees an
improvement over a baseline.

The final cell saves the plots, metrics, frozen traces and model snapshots.
Creating this notebook did not run scenario generation or any experiment.
