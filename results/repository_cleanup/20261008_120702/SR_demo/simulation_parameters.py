"""Physical and mobility defaults for the standalone spatial-reuse demo."""


def default_simulation_params():
    """Return a fresh dictionary containing the SR scenario parameters."""
    return {
        "area_sides": (50, 50),
        "time_step": 0.01,  # Physical slot duration, seconds.
        "alpha_6": 0.01,  # Mobility jump length, metres.
        "alpha_7": 10.0,  # Holding-time field smoothing length, metres.
        "mobility_field_points": 25,
        "sta_region_side_mean": 5.0,
        "sta_region_side_variance": 1.0,
        "channel_freqs": {38: 5.190},  # GHz; all APs share this channel.
        "ap_base_params": {
            "bandwidth": 40,  # MHz.
            "tx_power": 20,  # dBm.
            "psd_noise": -174,  # dBm/Hz.
            "shadowing_loss": 0,
            "breakpoint_dist": 40,
        },
        "sta_base_params": {
            "data_rates": [10, 30, 50],  # Offered demand, Mbps.
            "max_tx_power": 20,  # dBm.
        },
    }
