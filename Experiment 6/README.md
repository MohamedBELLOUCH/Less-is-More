# Model-based optimization

Run [Model_based_heuristic.ipynb](Model_based_heuristic.ipynb) after [Experiment 5](<../Experiment 5/README.md>). The notebook reads `simulation_parameters.json` and verifies the selected Xi and residual covariance matrix for each class. Install the optimization dependencies as described in the [project setup](../README.md).

MORBO, qNParEGO and NSGA-II optimize threshold sequences and repeated single thresholds. The always-upload baseline uses the same objective. For each of the four pairs in `{0.1, 10} x {0.1, 10}` for alpha 1 and alpha 7, use 20 deployments of 2,000 seconds and 20 predictions per deployment per candidate. Repeat optimization 20 times for 20 steps. Full counts and seeds are in the first code cell.

The reference uses compatible measured Experiment 5 results when available. Otherwise the notebook prepares a separate 200-tuple Sobol reference batch. Results are saved under `Results/model_based/normal/`.
