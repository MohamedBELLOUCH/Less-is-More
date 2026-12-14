# All MDP classes

Run [Experiment_3.ipynb](Experiment_3.ipynb) with `simulation_parameters.json`. Each AP retains its generated channel. All eligible APs participate whenever SR is enabled.

Compare joint training, SR with max-RSSI and RAPSOVA with fixed CCA at -81 dBm. The four panels raise the threshold for (4, 2), (5, 3), (8, 3) and channel 38 in turn. Use the same 2,000-second deployment and the final ten seconds for frozen ns-3 evaluation.

[Style.ipynb](Style.ipynb) requires the measured `figure_3_5.pkl` produced by this workflow. It saves `figure_3_5_styled.pdf`. Older illustrative PDFs, including the calibration and optimization examples in this folder, are historical outputs.
