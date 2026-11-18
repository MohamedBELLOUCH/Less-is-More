import numpy as np
from numbers import Integral, Real

from utils import matrix_representation
from python_radio import matched_link_snrs_db


def _validate_beta(beta):
    if (isinstance(beta, (bool, np.bool_)) or not isinstance(beta, Real)
            or not np.isfinite(beta) or beta < 0):
        raise ValueError('Reward beta must be nonnegative and finite')
    return float(beta)


class Cluster_Environment:
    """
    A class representing a WiFi 802.11ax network environment for RL-based load balancing.
    Manages APs and STAs, with state, action, and reward for downlink phase.
    """
    def __init__(self, stas, aps, seed=None, *, beta=.1):
        """
        Initialize the environment with APs and STAs.

        Args:
            num_aps (int): Number of Access Points.
            num_stas (int): Number of Stations.
            ap_params (list): List of dicts with AP parameters (position, central_freq, etc.).
            sta_params (list): List of dicts with STA parameters (position, data_rates, etc.).
            seed (int, optional): Random seed for reproducibility.
            beta (float): Nonnegative smoothing strength for required rates in rewards.
        """
        self.beta = _validate_beta(beta)
        if seed is not None:
            np.random.seed(seed)

        self.stas = stas
        self.aps = aps
        self.num_stas = len(stas)
        self.num_aps = len(aps)
        self.connection_matrix = np.zeros((self.num_stas, self.num_aps), dtype=int)  # Binary STA-AP connections

        # State dimensions: SINRs (num_stas * num_aps), STA data rates (num_stas), AP loads (num_aps)
        self.state_dim = (self.num_stas * self.num_aps) + self.num_stas + self.num_aps
        self.action_dim = (self.num_stas, self.num_aps)  # Binary matrix shape

    def reset(self, t=0.):
        """Clear associations at t without resetting the physical trajectories."""
        for sta in self.stas:
            sta.assign_to_ap(None, t)
        self.connection_matrix = np.zeros((self.num_stas, self.num_aps), dtype=int)
        for ap in self.aps:
            ap.update_load()
        return self._get_state(t)

    def get_max_rssi_association_matrix(self, t=0.):
        """Use each AP's radio model at the STA positions observed at t."""
        association = np.zeros((self.num_stas, self.num_aps), dtype=int)
        for i, sta in enumerate(self.stas):
            best = np.argmax([ap.calculate_rssi(sta.get_position(t)) for ap in self.aps])
            association[i, best] = 1
        return association

    def step(self, action_ind, decision_time, beta=None):
        """Apply an association and return its reward at decision_time.

        The caller observes the next state at the next decision instant.
        Omit beta to use the environment's configured reward smoothing.
        """
        self.set_action(action_ind, decision_time)
        return self._get_reward(decision_time, beta)

    def set_action(self, action_ind, decision_time=0.):
        """Apply a valid association index using the shared action encoding."""
        if (isinstance(action_ind, bool) or not isinstance(action_ind, Integral)
                or not 0 <= action_ind < self.num_aps ** self.num_stas):
            raise ValueError('Action index is outside the association action space')
        self.connection_matrix = matrix_representation(action_ind, self.num_stas, self.num_aps)
        for i, sta in enumerate(self.stas):
            sta.assign_to_ap(self.aps[np.argmax(self.connection_matrix[i])], decision_time)
        for ap in self.aps:
            ap.update_load()

    def _get_link_sinrs_db(self, t):
        """Return the shared radio model's AP-by-STA ratios in dB.

        Configured APs use ns-3-matched propagation and receiver noise. Otherwise
        preserve the legacy model and its first-AP radio parameters.
        Both analytical modes omit inter-AP interference and shadowing.
        No demand sampling or association changes occur here.
        """
        if getattr(self.aps[0], 'python_radio_config', None) is not None:
            return matched_link_snrs_db(self.stas, self.aps, t)
        ap_pos = np.array([ap.position for ap in self.aps])  # (num_aps, 3)
        sta_pos = np.array([sta.get_position(t) for sta in self.stas])  # (num_stas, 3)

        # Vectorized distance calculation
        distances = np.linalg.norm(sta_pos[:, np.newaxis] - ap_pos, axis=2)  # (num_stas, num_aps)

        # Vectorized path loss (log-distance model, no shadowing)
        fspl = 20 * np.log10(distances + 1e-6) + 20 * np.log10(self.aps[0].central_freq * 1e9 / 3e8)
        rssi = self.aps[0].tx_power - fspl  # (num_stas, num_aps)
        rssi = rssi.T  # AP-by-STA ordering used by the state vector.

        # Vectorized SNR
        noise_power = self.aps[0].psd_noise + 10 * np.log10(self.aps[0].bandwidth * 1e6)
        sinrs = rssi - noise_power  # (num_aps, num_stas)
        return sinrs

    def _get_state(self, t, *, required_rates=None):
        """Return [AP-by-STA SINRs in dB, required rates, AP loads].

        Evaluation may supply already sampled rates to share the same demand
        realization across policies. Omission retains training's per-call draws.
        """
        sinrs = self._get_link_sinrs_db(t)

        # STA data rates and AP loads
        data_rates = (np.array([sta.get_data_rate(t) for sta in self.stas])
                      if required_rates is None else np.asarray(required_rates, dtype=float))
        if (data_rates.shape != (self.num_stas,) or not np.isfinite(data_rates).all()
                or np.any(data_rates < 0)):
            raise ValueError('required_rates must contain one finite nonnegative rate per STA')
        loads = np.array([ap.load for ap in self.aps])  # (num_aps,)

        return np.concatenate([sinrs.flatten(), data_rates, loads])

    def get_theoretical_link_capacities(self, t):
        """Return the selected STA-AP link's Shannon capacity in Mbps per STA.

        Each capacity is B * log2(1 + 10**(SINR_dB / 10)), with B in MHz.
        Full bandwidth is used on every link, without dividing by AP load or
        imposing a required-rate cap. Unassociated STAs receive zero. These are
        link capacities, not simultaneous achievable rates from a MAC scheduler.
        This uses exactly the state's radio model, independently of beta and
        AP.throughput's legacy placeholder, without drawing new random demands.
        """
        sinrs_db = self._get_link_sinrs_db(t).T
        # logaddexp avoids overflow and correctly handles negative dB values.
        link_rates = (self.aps[0].bandwidth
                      * np.logaddexp(0., sinrs_db * (np.log(10.) / 10.)) / np.log(2.))
        return np.sum(self.connection_matrix * link_rates, axis=1)

    def get_theoretical_throughputs(self, t):
        """Return Real_code's load-shared throughput in Mbps for each STA.

        Each selected link's Shannon capacity is divided by the number of STAs
        associated with its AP. Unassociated STAs receive zero. Averaging this
        vector gives Real_code.ipynb's evaluate_mean_throughput metric, with its
        SINR indexing corrected to match the state's AP-by-STA storage order.
        Demand sampling and beta do not enter this evaluation metric.
        """
        capacities = self.get_theoretical_link_capacities(t)
        ap_loads = self.connection_matrix.sum(axis=0)
        assigned_loads = self.connection_matrix @ ap_loads
        return np.divide(capacities, assigned_loads, out=np.zeros(self.num_stas),
                         where=assigned_loads > 0)

    def _get_reward(self, decision_time, beta=None):
        """
        Compute the association reward with smoothed required data rates.

        d_smooth = mean(d) + (d - mean(d)) * exp(-beta * range(d) * abs(d - mean(d))).
        Zero beta preserves individual demands; larger beta shrinks deviations
        toward the current cluster mean. This is across-STA, not temporal smoothing.

        Returns:
            float: Reward value.
        """
        # Keep older serialized environments usable when they have no beta field.
        beta = _validate_beta(getattr(self, 'beta', .1) if beta is None else beta)
        S = self._get_state(decision_time)
        sinrs = S[:self.num_stas*self.num_aps].reshape(self.num_aps, self.num_stas).T
        data_rates = S[self.num_stas*self.num_aps: self.num_stas*self.num_aps + self.num_stas]
        loads = S[-self.num_aps:]
        c = self.connection_matrix
        m = np.mean(data_rates)
        coeff = max(data_rates)-min(data_rates)
        smooth_rates = data_rates
        if coeff != 0:
            smooth_rates = np.array([m+(x-m)*np.exp(-beta*coeff*np.abs(x-m)) for x in data_rates])
        if getattr(self, 'reward_mode', 'legacy') == 'shannon_demand_load_v1':
            # Explicit opt-in for Experiment 2's interference-aware Python radio.
            capacities = self.get_theoretical_link_capacities(decision_time)
            denominator = smooth_rates * np.log1p(c @ loads)
            return float(np.divide(capacities, denominator, out=np.zeros_like(capacities),
                                   where=denominator > 0).sum())
        r = 0
        for n in range(self.num_stas):
            for m in range(self.num_aps):
                if c[n, m]:
                    r += (self.aps[0].bandwidth*np.log(1 + sinrs[n, m]))/(smooth_rates[n]*(np.log(loads[m]+1)))
                    #r += (self.aps[0].bandwidth*np.log(1 + sinrs[n, m]))/(data_rates[n]*(np.log(loads[m]+1)))
        return r
