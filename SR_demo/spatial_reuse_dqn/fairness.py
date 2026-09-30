"""STA-throughput fairness used in Bardou et al., MSWiM 2021, Figure 7."""

import numpy as np


def jain_throughput_index(sta_throughputs_mbps):
    """Jain's index over a vector of per-STA measured throughputs.

    Pass each STA's mean throughput over the common observation window, including
    STAs with zero throughput. Return NaN if every throughput is zero (0/0), rather
    than interpreting a completely unserved network as perfectly fair.
    """
    values = np.asarray(sta_throughputs_mbps)
    if (values.dtype.kind not in 'iuf' or values.ndim != 1 or values.size == 0
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError('STA throughputs must be a nonempty finite nonnegative numeric vector')
    values = values.astype(float)
    peak = float(values.max())
    if peak == 0.:
        return float('nan')
    # Jain is scale-invariant; scaling avoids squaring large or tiny rates.
    scaled = values / peak
    return float(scaled.sum() ** 2 / (len(scaled) * np.square(scaled).sum()))
