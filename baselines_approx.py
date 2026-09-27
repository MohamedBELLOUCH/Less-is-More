"""Reward-approximated Strategy 2 and raw collaboration, plus max-RSSI.

The collaboration functions require the OU calibration matrix Xi and return
(overhead, instability, transitions, STAs, APs). These simulate rewards, not
learned association decisions. Max-RSSI is the same baseline as in true mode.
"""

from qdb import QDBMS
from simulation import simulate_collaboration, simulate_max_RSSI_association

__all__ = ["simulate_strategy_2", "simulate_raw_collaboration_scheme",
           "simulate_max_RSSI_association"]


def simulate_strategy_2(scenario, threshold_sequences, Xi, omega=0, horizon=-1, *, max_thresholds=None, architecture=None):
    """Use one [0, 20] threshold sequence of class-horizon length per MDP class."""
    return simulate_collaboration(
        scenario, threshold_sequences=threshold_sequences, max_thresholds=max_thresholds, architecture=architecture, Xi=Xi, omega=omega,
        approximate=True, horizon=horizon
    )[:5]


def simulate_raw_collaboration_scheme(scenario, Xi, horizon=-1, *, architecture=None):
    """Raw collaboration has no threshold argument."""
    return simulate_collaboration(
        scenario, Xi=Xi, approximate=True, raw=True, horizon=horizon, architecture=architecture
    )[:5]
