# Objective space

Run [objective_spaces.ipynb](objective_spaces.ipynb) with `simulation_parameters.json`. Generate 20 deployments and apply the same 200 Sobol threshold tuples to each. Every eligible AP participates on its generated channel. Each class receives at least one threshold, with length given by the ceiling of its mean event count. Additional events use the maximum feasible threshold.

Each panel minimizes uplink overhead in MB and negated learning performance. Its reference point contains the two component-wise maxima for that class. The Robustify-then-Scalarize front uses each tuple's mean measurements. The expected Pareto front averages the scenario-specific fronts using the same reference point.

The notebook saves the threshold design, `class_metrics.csv`, plot dictionaries and PDFs.
