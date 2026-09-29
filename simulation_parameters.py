"""Shared simulation defaults for getting_back and fixed-cluster toy experiments."""


def default_simulation_params():
    """Return a fresh parameter dictionary on every call."""
    ap_base_params = {
        'bandwidth': 40,
        'tx_power': 20,
        'psd_noise': -174,
        'shadowing_loss': 0,
        'breakpoint_dist': 40
    }

    channel_freqs = {
        38: 5.190,
        46: 5.230,
        151: 5.755,
        159: 5.795
    }

    sta_base_params = {
        'data_rates': [10, 30, 50],
        'max_tx_power': 20,
    }

    simulation_params = {
        "architecture": "RAPSOVA",  # Select per MDP class; DQN/DQA/AQL force one model type.
        "zeta_small": 27,  # DQN for action-space cardinality <= 27.
        "zeta_high": 3**5,   # DQA for 27 < cardinality <= 243; AQL above 243.
        "N_APs": 30,  # Expected AP count (zeta); actual count is random.
        "alpha_1": 30.0,  # Large value: weak clustering, approaching a PPP.
        "ap_placement_sigma": 5.0,  # Uniform offspring disk radius, metres.
        # AP periods: independent exponentials; all APs start active at t=0.
        "alpha_2": 4000.0,  # Mean ACTIVE duration, seconds.
        "alpha_3": 4000.0,  # Mean INACTIVE duration, seconds.
        # One network-wide Poisson arrival stream; initially no active STAs.
        "alpha_4": 40.0,    # Mean STA interarrival time, seconds.
        "alpha_5": 1000.0,  # Mean STA sojourn time, seconds.
        # Continuous-time grid mobility (distances in meters).
        "alpha_6": 0.01,  # Horizontal/vertical jump length.
        "alpha_7": 10.0, # Spatial smoothing length of the mean holding-time field.
        "mobility_field_points": 25, # Number n of shared random field control points.
        # Each STA has its own rectangle; its two sides are independent normal draws.
        "sta_region_side_mean": 5.0,      # Mean side length, metres.
        "sta_region_side_variance": 1.0, # Side-length variance, square metres.
        # network area
        "area_sides": (50, 50),
        # Base grid for max-RSSI and metric sampling, in seconds. Physical
        # activation/mobility events also occur between grid instants.
        # Learned response interval for class (n STAs, m APs): time_step + m**n/4000.
        "time_step": 0.01,
        # Joint experiments opt in; existing RAPSOVA notebooks keep their clocks.
        "sr_enabled": False,
        "sr_time_step": 0.01,
        "sr_mdp_horizons": {channel: 10000 for channel in channel_freqs},  # Aggregation rounds per channel.
        "sr_upload_frequency": 1000,  # Physical SR slots, independently of AP count.
        # Radio channel parameters
        "ap_base_params": ap_base_params,
        "channel_freqs": channel_freqs,
        "sta_base_params": sta_base_params,
        # controller capacity
        "controller_capacity": (7, 3),
        # A separate occurrence horizon for every (STA count, AP count).
        # Generation stops only when ALL observed counts are strictly greater.
        "mdp_horizons": {
            (n, m): 3 for n in range(2, 8) for m in range(2, 4)
        },
        # Optional abort guard; an unmet target raises instead of saving a scenario.
        # "max_generation_steps": 100000,
        }
    return simulation_params


def joint_simulation_params():
    """Joint toy defaults; preserve existing standalone notebook horizons."""
    params = default_simulation_params()
    params['sr_enabled'] = True
    params['mdp_horizons'] = {pair: 10000 for pair in params['mdp_horizons']}
    params['sr_mdp_horizons'] = {channel: 10000 for channel in params['channel_freqs']}
    return params
