# Calibration error

Run [Experiment_5.ipynb](Experiment_5.ipynb) with `paper_parameters.json`. The breadths are 5, 10, 15 and 20. The depths are 2, 3, 4 and 5. Each of the 14 RAPSOVA classes and four SR channels receives its own grid of 16 fits.

Each fit uses 20 to 40 episodes per RAPSOVA visit or 1,000 slots per SR round. For validation, 20 deployments share 200 Sobol tuples with 20 repetitions over 2,000 seconds. Each prediction uses the fitted Xi and residual covariance. The same 80,000 measured simulation references are reused across the 16 grid points.

Zero reference values are excluded from percentage error. If a component has no valid references, its RMSPE remains undefined. Inspect the coverage tables and [calibration_diagnostics.ipynb](calibration_diagnostics.ipynb). The four displayed classes are (4, 2), (5, 3), (8, 3) and channel 38.

Select each class's minimum root mean square of the two RMSPEs. Ties prefer fewer visits, then smaller breadth and depth. The notebook exports the selected Xi and Sigma to `Calibration matrices/` once all classes have finite selections. [Calibrate_all_MDP_classes.ipynb](Calibrate_all_MDP_classes.ipynb) re-exports these selections without refitting. Experiment 6 checks the saved provenance.

The RAPSOVA and SR notebooks are standalone diagnostics. They read `simulation_parameters.json` and `sr_simulation_parameters.json`, respectively. The RAPSOVA comparison diagnostic inherits Experiment 1 controls.
