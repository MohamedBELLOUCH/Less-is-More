# Preserved model and metric contracts

The cleanup changes organization, not scientific definitions. Experiment JSON files and notebook controls remain the source of parameter values.

- A RAPSOVA class `(n, m)` contains `n` STAs and `m` APs, with `m**n` association actions. Architecture routing uses the configured `zeta_small` and `zeta_high` cutoffs. Its response interval is `time_step + m**n / 4000`; max-RSSI uses `time_step`.
- Scenario duration determines generation length. Diagnostic triggering-event limits and threshold-sequence lengths remain separate controls. SR triggering events count aggregation rounds, including empty rounds.
- RAPSOVA local quality is the arithmetic mean of completed local episode rewards. Uploads require `Q_local - Q_global > threshold`; an accepted update replaces the global model and quality. Normalized thresholds in the optimization experiments use their existing scaling: `15*n*m*u` for RAPSOVA and `10*u` for SR.
- Selected-link Shannon capacity is `B*log2(1 + SINR_linear)`. The agreed throughput metric divides each selected link's capacity by the number of STAs associated with its AP, then averages across STAs. An unassociated STA contributes zero. This is distinct from delivered throughput measured by the slotted model or ns-3.
- Fairness is Jain's index over AP loads, where each AP load is the sum of its associated STAs' required data rates. Network evaluation first computes it within each cluster, then averages across clusters. Existing window averaging and empty-cluster conventions are unchanged.
- Overhead counts uploaded model values and their quality scalar. Learning performance remains `sum(f)`, with the existing exponential reward normalization. Optimization negates learning performance for minimization. Per-experiment conventions for terminal events and summed classes are unchanged.
- `beta` smooths simultaneous STA demands toward their cluster mean; it is not temporal smoothing. The existing legacy and Shannon-based reward modes remain separate from evaluation metrics.

The AST contract fixture in `tests/fixtures/agreed_metrics.json` protects the agreed metric implementations. `tests/reference_metrics.py` retains the independent corrected load-sharing reference from the retired historical notebook. Other regression tests cover upload gates, frozen-model evaluation, response timing, federation, prediction, caching, and physical-model parameters.
