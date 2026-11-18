import numpy as np
import random
from mobility import GridMobility
from python_radio import path_loss_db, noise_power_dbm


class STA:
    """
    A class representing a Station (STA) in an 802.11ax WiFi environment.
    Supports a centralized controller for load balancing in the downlink phase.
    """
    def __init__(
            self,
            sta_id,
            arrival_time,
            sojourn_period,
            area,
            data_rates, 
            time_step,
            mobility_lambda=None,
            mobility_func_params = (np.inf, -np.inf),
            delta=0.1, 
            mobility_status='mobile', 
            max_tx_power=20.0,
            trajectory_horizon=None,
            *, alpha_6=None, mobility_field=None,
            ):
        """
        Initialize the Station with given parameters.

        Args:
            sta_id (str): Unique identifier for the STA.
            position (tuple): (x, y, z) coordinates of the STA in meters.
            data_rates (float): Minimum required data rate in Mbps.
            mobility_status (str): Mobility status ('static' or 'mobile').
            max_tx_power (float): Maximum transmit power in dBm (default: 20 dBm).
        """
        self.sta_id = sta_id
        self.arrival_time = arrival_time
        self.sojourn_period = sojourn_period #the period at which the STA stays
        self.data_rates = data_rates  # Mbps
        self.mobility_status = mobility_status  # 'static' or 'mobile'
        self.max_tx_power = max_tx_power  # dBm
        self.connected_ap = None  # Reference to connected AP (AP object or None)
        self.current_rssi = 0.0  # Current RSSI in dBm
        self.current_snr = 0.0  # Current SNR in dB
        self.current_data_rate = 0.0  # Current achievable data rate in Mbps
        self.delta = delta # Step size function
        self.mobility_state = np.array([0, 0, 0]) # Previous step size
        self.CCA_threshold = -82
        self.area = area
        self.mobility_lambda = mobility_lambda
        self.time_step = time_step

        self.association_history = []

        if (alpha_6 is None) != (mobility_field is None):
            raise ValueError("alpha_6 and mobility_field must be supplied together")
        self._mobility = None
        if mobility_field is not None:
            self._mobility = GridMobility(area, alpha_6, mobility_field, arrival_time)
            self.position = self._mobility.position_at(arrival_time).copy()
            self.trajectory = self._mobility.trajectory
        else:
            # Retain old object construction/serialized trajectories for saved scenarios.
            if mobility_lambda is None:
                raise ValueError("New mobility requires alpha_6 and mobility_field")
            self.position = np.random.uniform(
                low=(area[0], area[2]), high=(area[1], area[3]), size=2)
            self.trajectory = {0: self.position.copy()}
            self._mobility_direction = np.random.choice(range(-1, 2), size=2)
            self._mobility_func_params = mobility_func_params
        self.ensure_trajectory(sojourn_period if trajectory_horizon is None else trajectory_horizon)
        self.closest_AP = None

    def extend_trajectory(self, sojourn_period):
        """Extend this STA session without resampling its existing trajectory."""
        if sojourn_period < self.sojourn_period:
            raise ValueError("Cannot shorten an existing STA trajectory")
        self.sojourn_period = sojourn_period
        self.ensure_trajectory(sojourn_period)

    def ensure_trajectory(self, elapsed):
        """Generate positions as needed without changing the sampled lifetime.

        ``elapsed`` is measured from arrival. A long sojourn need not be fully
        simulated when the scenario stops earlier.
        """
        if getattr(self, '_mobility', None) is not None:
            self.ensure_position_at(self.arrival_time + min(elapsed, self.sojourn_period))
            return
        final_step = int(round(min(elapsed, self.sojourn_period) / self.time_step))
        for p in range(len(self.trajectory) - 1, final_step):
            r_x, r_y = np.random.rand(), np.random.rand()
            if r_x > self.mobility_lambda:
                self._mobility_direction[0] = np.random.choice(range(-1, 2))
            if r_y > self.mobility_lambda:
                self._mobility_direction[1] = np.random.choice(range(-1, 2))
            position = self.trajectory[p]
            lo, hi = self._mobility_func_params
            step_size = self.delta * (1 + (lo <= position[0] <= hi))
            self.trajectory[p + 1] = position + step_size * self._mobility_direction

    @property
    def next_mobility_time(self):
        model = getattr(self, '_mobility', None)
        return np.inf if model is None else model.next_jump

    def ensure_position_at(self, t):
        model = getattr(self, '_mobility', None)
        if model is None:
            self.ensure_trajectory(t - self.arrival_time)
        else:
            departure = self.arrival_time + self.sojourn_period
            model.advance(min(t, np.nextafter(departure, -np.inf)))

    def is_active(self, t):
        return self.arrival_time <= t and t < self.arrival_time + self.sojourn_period
    
    def update_closest_AP(self, ap):
        self.closest_AP = ap

    def get_position(self, t):
        if getattr(self, '_mobility', None) is not None:
            return self._mobility.position_at(t)
        p = int((t-self.arrival_time)/self.time_step)
        return self.trajectory[p]
    
    def get_data_rate(self, t):
        # p = int((t-self.arrival_time)/self.time_step)
        # if p not in self.data_rate_history:
        #     print("Warning !", p, len(self.data_rate_history.keys()))
        #     p = 0
        return np.random.choice(self.data_rates)

    def move(self, t):
        self.position = self.get_position(t).copy()

    def get_current_ap(self, t):
        past_assigned_aps = [h[1] for h in self.association_history if h[0] <= t]
        if not len(past_assigned_aps):
            return None # the STA is not associated yet
        if past_assigned_aps[-1] is None or not past_assigned_aps[-1].is_active(t):
            return None # the assigned AP is turned off at this moment
        return past_assigned_aps[-1]

    def calculate_data_rate(self, snr):
        """
        Estimate achievable data rate based on SNR (simplified model).

        Args:
            snr (float): Signal-to-Noise Ratio in dB.

        Returns:
            float: Estimated data rate in Mbps.
        """
        # Simplified mapping of SNR to data rate for 802.11ax (MCS 0-11, 20 MHz example)
        if snr < 5:
            return 0.0
        elif snr < 10:
            return 8.6  # MCS 0, 20 MHz
        elif snr < 15:
            return 17.2  # MCS 1
        elif snr < 20:
            return 34.4  # MCS 3
        elif snr < 25:
            return 68.8  # MCS 5
        else:
            return 86.7  # MCS 7, conservative for 20 MHz

    def update_signal_quality(self, ap, t):
        """
        Update RSSI, SNR, and data rate based on the AP's signal.

        Args:
            ap (AP): Access Point object to calculate signal quality from.
        """
        position = self.get_position(t)
        self.current_rssi = ap.calculate_rssi(position)
        self.current_snr = ap.calculate_snr(position)
        self.current_data_rate = self.calculate_data_rate(self.current_snr)

    def assign_to_ap(self, ap, t):
        """
        Assign the STA to an AP as decided by the controller.

        Args:
            ap (AP or None): Access Point object to assign to, or None to disconnect.
        """
        if self.connected_ap:
            self.connected_ap.disconnect_sta(self)
        self.connected_ap = ap
        if ap:
            ap.connect_sta(self)
            self.update_signal_quality(ap, t)
        else:
            self.current_rssi = 0.0
            self.current_snr = 0.0
            self.current_data_rate = 0.0

        self.association_history.append([t, ap])

    def evaluate_ap_suitability(self, ap):
        """
        Evaluate if an AP meets the STA's requirements based on data rate.
        Used by the controller to inform RL decisions.

        Args:
            ap (AP): Access Point object to evaluate.

        Returns:
            dict: Suitability metrics including achievable data rate, RSSI, and SNR.
        """
        self.update_signal_quality(ap)
        return {
            'ap_id': ap.ap_id,
            'suitable': self.current_data_rate >= self.data_rates,
            'data_rate': self.current_data_rate,
            'rssi': self.current_rssi,
            'snr': self.current_snr
        }

    def get_state(self):
        """
        Get the current state of the STA for reinforcement learning.

        Returns:
            dict: State information including position, data rate, and connection status.
        """
        return {
            'sta_id': self.sta_id,
            'position': tuple(self.position),
            'data_rates': self.data_rates,
            'current_data_rate': self.current_data_rate,
            'current_snr': self.current_snr,
            'current_rssi': self.current_rssi,
            'connected_ap_id': self.connected_ap.ap_id if self.connected_ap else None,
            'mobility_status': self.mobility_status
        }
    

class AP:
    """
    A class representing an 802.11ax Access Point (AP) for WiFi environment simulation.
    Supports parameters for load balancing in the downlink phase.
    """
    def __init__(
            self,
            ap_id,
            position,
            activation_durations,
            central_freq, 
            bandwidth, 
            tx_power,
            psd_noise, 
            shadowing_loss, 
            breakpoint_dist
            ):
        """
        Initialize the Access Point with given parameters.

        Args:
            ap_id (str): Unique identifier for the AP.
            position (tuple): (x, y, z) coordinates of the AP in meters.
            central_freq (float): Central frequency in GHz (e.g., 2.4, 5, 6).
            bandwidth (float): Channel bandwidth in MHz (e.g., 20, 40, 80, 160).
            tx_power (float): Transmit power in dBm.
            psd_noise (float): Power Spectral Density of noise in dBm/Hz.
            shadowing_loss (float): Shadowing loss standard deviation in dB.
            breakpoint_dist (float): Breakpoint distance for path loss model in meters.
        """
        self.ap_id = ap_id
        self.position = np.array(position, dtype=float)
        self.activation_durations = activation_durations
        self.central_freq = central_freq  # GHz
        self.bandwidth = bandwidth  # MHz
        self.tx_power = tx_power  # dBm
        self.psd_noise = psd_noise  # dBm/Hz
        self.shadowing_loss = shadowing_loss  # dB
        self.breakpoint_dist = breakpoint_dist  # meters
        self.connected_stas = []  # List to store connected stations
        self.throughput = 0.0  # Current throughput in Mbps
        self.load = 0.0  # Load metric (e.g., number of STAs or resource utilization)
        self.CCA_threshold = -82
        self.cluster_membership_history = {}

    def is_active(self, t):
        for duration in self.activation_durations:
            if t < duration[1]:
                return duration[0] <= t
        return False

    def calculate_distance(self, sta_position):
        """
        Calculate Euclidean distance to a station.

        Args:
            sta_position (tuple): (x, y, z) coordinates of the station in meters.

        Returns:
            float: Distance in meters.
        """
        sta_pos = np.array(sta_position, dtype=float)
        return np.linalg.norm(self.position - sta_pos)

    def calculate_path_loss(self, distance):
        """
        Calculate path loss using a two-slope model for 802.11ax.

        Args:
            distance (float): Distance to the station in meters.

        Returns:
            float: Path loss in dB.
        """
        config = getattr(self, 'python_radio_config', None)
        if config is not None:
            return float(path_loss_db(distance, config))
        if distance <= 0:
            return 0.0

        # Free space path loss up to breakpoint distance
        fspl = 20 * np.log10(distance) + 20 * np.log10(self.central_freq * 1e9 / 3e8)

        if distance <= self.breakpoint_dist:
            path_loss = fspl + np.random.normal(0, self.shadowing_loss)
        else:
            # Beyond breakpoint, add additional attenuation
            additional_loss = 35 * np.log10(distance / self.breakpoint_dist)
            path_loss = fspl + additional_loss + np.random.normal(0, self.shadowing_loss)

        return path_loss

    def calculate_rssi(self, sta_position):
        """
        Calculate Received Signal Strength Indicator (RSSI) at the station.

        Args:
            sta_position (tuple): (x, y, z) coordinates of the station.

        Returns:
            float: RSSI in dBm.
        """
        distance = self.calculate_distance(sta_position)
        path_loss = self.calculate_path_loss(distance)
        rssi = self.tx_power - path_loss
        return rssi

    def calculate_snr(self, sta_position):
        """
        Calculate Signal-to-Noise Ratio (SNR) at the station.

        Args:
            sta_position (tuple): (x, y, z) coordinates of the station.

        Returns:
            float: SNR in dB.
        """
        rssi = self.calculate_rssi(sta_position)
        config = getattr(self, 'python_radio_config', None)
        noise_power = (noise_power_dbm(self.bandwidth, config) if config is not None
                       else self.psd_noise + 10 * np.log10(self.bandwidth * 1e6))
        snr = rssi - noise_power
        return snr

    def connect_sta(self, sta):
        """
        Connect a station to this AP.

        Args:
            sta_id (str): Unique identifier for the station.
        """
        if sta not in self.connected_stas:
            self.connected_stas.append(sta)
            self.update_load()

    def disconnect_sta(self, sta):
        """
        Disconnect a station from this AP.

        Args:
            sta_id (str): Unique identifier for the station.
        """
        if sta in self.connected_stas:
            self.connected_stas.remove(sta)
            self.update_load()

    def update_load(self):
        """
        Update the load metric based on the number of connected stations.
        This can be extended for reinforcement learning-based load balancing.
        """
        self.load = len(self.connected_stas)
        # Placeholder for throughput calculation (can be enhanced based on SNR, MCS, etc.)
        self.throughput = self.load * 50.0  # Example: 50 Mbps per STA

    def get_state(self):
        """
        Get the current state of the AP for reinforcement learning.

        Returns:
            dict: State information including load, throughput, and number of STAs.
        """
        return {
            'ap_id': self.ap_id,
            'load': self.load,
            'num_stas': len(self.connected_stas)
            # required data rate by each sta
            # snr value from each sta
        }
