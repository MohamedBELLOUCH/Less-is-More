"""Network-wide Poisson STA arrivals and exponential sojourns (Section III-B)."""

from numbers import Real

import numpy as np


def validate_sta_means(alpha_4, alpha_5):
    for name, value in (("alpha_4", alpha_4), ("alpha_5", alpha_5)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite mean duration in seconds")
    return float(alpha_4), float(alpha_5)


class STAArrivals:
    """Each arrival is a new STA; departures never gate subsequent arrivals.

    The network starts empty. Interarrival times have mean alpha_4 seconds,
    sojourns have mean alpha_5 seconds. No fixed population cap is imposed.
    """

    def __init__(self, alpha_4, alpha_5, rng=None):
        self.alpha_4, self.alpha_5 = validate_sta_means(alpha_4, alpha_5)
        self.rng = np.random if rng is None else rng
        self.next_arrival = self._next_time(0.0, self.alpha_4)

    def _next_time(self, start, mean):
        end = start + float(self.rng.exponential(scale=mean))
        return end if end > start else float(np.nextafter(start, np.inf))

    def pop_next(self):
        """Return (arrival time, full sojourn duration) and schedule the next arrival."""
        arrival = self.next_arrival
        departure = self._next_time(arrival, self.alpha_5)
        self.next_arrival = self._next_time(arrival, self.alpha_4)
        return arrival, departure - arrival
