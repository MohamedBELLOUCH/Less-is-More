"""True simulations of Strategy 2, raw collaboration, and max-RSSI.

Collaboration functions return (overhead, instability, transitions, STAs, APs).
Max-RSSI returns (STAs, APs). Horizon counts master event instants; -1 uses all.
"""

from qdb import QDBMS
from simulation import simulate_collaboration, simulate_max_RSSI_association

__all__ = ["simulate_strategy_2", "simulate_raw_collaboration_scheme",
           "simulate_max_RSSI_association"]


def simulate_strategy_2(scenario, threshold_sequences, omega=0, horizon=-1, *, max_thresholds=None,
                        architecture=None, return_qdb=False):
    """Run true Strategy 2; return_qdb adds its final QDB as a sixth result."""
    result = simulate_collaboration(
        scenario, threshold_sequences=threshold_sequences, max_thresholds=max_thresholds,
        architecture=architecture, omega=omega, horizon=horizon, return_qdb=return_qdb,
    )
    return (*result[:5], result[-1]) if return_qdb else result[:5]


def simulate_raw_collaboration_scheme(scenario, horizon=-1, *, architecture=None):
    """Upload every local update and replace the global model unconditionally."""
    return simulate_collaboration(scenario, raw=True, horizon=horizon, architecture=architecture)[:5]
