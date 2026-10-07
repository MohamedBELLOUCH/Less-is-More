# Cosmic Octopi front definitions

`experiment_analysis/random_pareto_fronts.py` adapts the RTS and expected radial
front algorithms from Mohamed Bellouch's Cosmic Octopi repository (MIT):

- `Cosmic Octopi/front_utils.py`
- `Pareto fronts/script.py`
- `Paper plots/Preliminaries and ablations.ipynb`

The adaptation is vectorized for minimization, retains the source's
sequence-major grouping, and handles constant objective axes. No STR code is
included, and the Cosmic Octopi repository is not a runtime dependency.
