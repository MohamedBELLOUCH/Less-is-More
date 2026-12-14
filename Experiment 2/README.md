# One MDP class per framework

Run [Experiment_2.ipynb](Experiment_2.ipynb) from the top. The notebook reads `simulation_parameters.json`. It reuses a compatible deployment or generates one with seed 42. Every AP is placed on channel 38 and participates whenever SR is enabled.

The four joint configurations combine RAPSOVA thresholds 0 and 225 for class (5, 3) with SR thresholds 0 and 10. Four standalone runs supply the comparisons. SR alone uses max-RSSI association. RAPSOVA alone uses fixed CCA at -82 dBm.

Training covers all 2,000 seconds. Frozen ns-3 evaluation replays the last ten seconds with the same demands for every policy. The radar plots use measured throughput, overhead, learning performance, delivered throughput and AP-demand Jain fairness.
