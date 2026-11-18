"""Read-only physical action checks for the isolated spatial-reuse toy."""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np

from .toy_environment import SpatialReuseEnvironment


def diagnose_cca_actions(scenario, cca_thresholds_dbm, *, num_slots=1000,
                         history_length=10, downlink_fraction=.5,
                         initial_cca_dbm=-82.):
    """Compare uniform CCA policies on the same initial physical/traffic slots.

    Every candidate starts at slot zero with empty queues and interference
    histories. There is no training or implicit warm-up. ``initial_cca_dbm`` is
    the environment's initial setting; the candidate replaces it at every
    transmitter before the first measured slot. Only the common scenario trace
    is shared; all queues, histories, clocks and CCA arrays are independent.

    Behavior groups are numbered from one in candidate order. Two candidates
    share a group only when their full active-transmitter masks AND per-device
    throughput arrays are exactly equal. Similar aggregate means alone do not
    establish equivalence. An equivalence result concerns this trace prefix and
    uniform policies, not arbitrary future states or mixed device thresholds.

    Foreign-power percentiles cover links between different current AP cells
    over these slots. Zero power is reported as -inf dBm; a scenario with no
    foreign-cell links returns None for all three percentiles. Experimental
    thresholds below -82 dBm are accepted; thresholds must remain <= -10 dBm.
    """
    if (isinstance(num_slots, (bool, np.bool_)) or not isinstance(num_slots, Integral)
            or num_slots < 1):
        raise ValueError('num_slots must be a positive integer')
    num_slots = int(num_slots)
    try:
        thresholds = np.asarray(cca_thresholds_dbm, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('cca_thresholds_dbm must be a finite one-dimensional sequence') from error
    if (thresholds.ndim != 1 or not len(thresholds)
            or not np.isfinite(thresholds).all() or np.any(thresholds > -10.)
            or len(np.unique(thresholds)) != len(thresholds)):
        raise ValueError('cca_thresholds_dbm must contain distinct finite values <= -10 dBm')
    if (isinstance(initial_cca_dbm, (bool, np.bool_))
            or not isinstance(initial_cca_dbm, Real)
            or not np.isfinite(initial_cca_dbm) or initial_cca_dbm > -10.):
        raise ValueError('initial_cca_dbm must be finite and <= -10 dBm')
    template = SpatialReuseEnvironment(
        scenario, initial_cca_dbm=initial_cca_dbm, history_length=history_length,
        downlink_fraction=downlink_fraction,
    )
    if num_slots > scenario.num_slots:
        raise ValueError('num_slots must not exceed the available scenario trace')

    owners = np.c_[np.broadcast_to(np.arange(scenario.num_aps),
                                  (num_slots, scenario.num_aps)),
                   scenario.associations[:num_slots]]
    foreign = owners[:, :, None] != owners[:, None, :]
    powers = scenario.received_power_mw[:num_slots][foreign]
    if len(powers):
        with np.errstate(divide='ignore'):
            dbm = 10. * np.log10(powers)
        percentiles = {'p0': float(dbm.min()), 'p50': float(np.median(dbm)),
                       'p100': float(dbm.max())}
    else:
        percentiles = dict.fromkeys(('p0', 'p50', 'p100'))

    rows, behaviors = [], []
    for threshold in thresholds:
        environment = deepcopy(template, memo={id(scenario): scenario})
        environment.thresholds_dbm[:] = threshold
        measured = environment.advance(num_slots)
        active = measured['active_transmitters']
        device_rates = measured['device_throughputs_mbps']
        for group, (other_active, other_rates) in enumerate(behaviors, start=1):
            if np.array_equal(active, other_active) and np.array_equal(device_rates, other_rates):
                break
        else:
            behaviors.append((active, device_rates))
            group = len(behaviors)
        rows.append({
            'cca_dbm': float(threshold),
            'network_throughput_mbps': float(measured['network_throughputs_mbps'].mean()),
            'mean_active_transmitters': float(active.sum(axis=1).mean()),
            'behavior_group': group,
        })
    return {
        'rows': rows,
        'num_slots': num_slots,
        'foreign_power_dbm_percentiles': percentiles,
        'distinct_behaviors': len(behaviors),
        'all_actions_equivalent': len(behaviors) == 1,
    }
