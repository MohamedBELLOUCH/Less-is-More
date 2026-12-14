# Model-free optimization

Run [Model_free_heuristic.ipynb](Model_free_heuristic.ipynb) with `simulation_parameters.json`. Scalarized UCB, Scalarized KG and Pareto UCB receive feedback from network simulations. Compare threshold sequences, single-threshold recommendations and always upload.

For each of the four pairs in `{0.1, 10} x {0.1, 10}` for alpha 1 and alpha 7, use 20 deployments lasting 2,000 seconds, 20 simulation repetitions and 20 evaluation repetitions. The first code cell sets the 20 independent runs, 20 checkpoints and 200 reference tuples.

A compatible measured reference can be reused. Otherwise the notebook prepares a reference using Simulate. It requires no calibration matrices. Results are saved under `Results/model_free/normal/`.
