"""Strategy 2 with normalized reward diagnostics from approximate simulation."""

from qdb import QDBMS
from simulation import reward_metrics, simulate_collaboration

__all__ = ["simulate_strategy_2"]


def simulate_strategy_2(scenario, threshold_sequences, Xi, omega=0, horizon=-1, *, max_thresholds=None, architecture=None):
    """Return overhead, instability, transitions, STAs, APs, GSCRs, best, worst."""
    result = simulate_collaboration(
        scenario, threshold_sequences=threshold_sequences, max_thresholds=max_thresholds, architecture=architecture, Xi=Xi, omega=omega,
        approximate=True, horizon=horizon
    )
    _, normalized, _, _ = reward_metrics(result[5])
    return (*result[:5], normalized, *result[6:])
