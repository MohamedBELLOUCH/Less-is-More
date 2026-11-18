"""Strategy 2 with agent-level diagnostics from true simulation."""

from qdb import QDBMS
from simulation import simulate_collaboration

__all__ = ["simulate_strategy_2"]


def simulate_strategy_2(scenario, threshold_sequences, omega=0, horizon=-1, *, max_thresholds=None,
                        architecture=None, return_qdb=False):
    """Return eight diagnostics; return_qdb appends the final database as a ninth."""
    return simulate_collaboration(
        scenario, threshold_sequences=threshold_sequences, max_thresholds=max_thresholds,
        architecture=architecture, omega=omega, horizon=horizon, return_qdb=return_qdb,
    )
