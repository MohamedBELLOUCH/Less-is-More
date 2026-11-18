"""Count threshold-triggering events without running either framework's training."""

import json
from numbers import Integral
from pathlib import Path
from statistics import median

from architectures import class_architectures
from scenario_duration import validate_scenario_duration
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION, validate_sr_parameters
from spatial_reuse_dqn.participation import sr_participation_enabled


def load_horizon_settings(parameters_path):
    """Reread the JSON; separate batch seeds from physical scenario parameters."""
    params = json.loads(Path(parameters_path).read_text(encoding="utf-8"))
    options = params.pop("experiment")
    seeds = options["scenario_seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(isinstance(seed, bool) or not isinstance(seed, Integral)
                   or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("experiment.scenario_seeds must be distinct integers in [0, 2**32)")
    if params.get("radio_backend") != "python":
        raise ValueError("Horizon selection uses the Python scenario generator")
    if params.get("sr_enabled") is not True:
        raise ValueError("sr_enabled must be true to count both frameworks' classes")
    params["simulation_time_horizon"] = validate_scenario_duration(params)
    class_architectures(params)
    validate_sr_parameters(params)
    return params, tuple(seeds)


def count_triggering_events(scenario):
    """Return counts keyed by RAPSOVA (n, m) tuples and configured SR channels.

    RAPSOVA consumes one threshold per class upload instant, even when several
    controllers upload simultaneously or no update passes the gate. Only upload
    instants present in the controller's actual decision schedule count. SR
    consumes one threshold per scheduled aggregation round, including empty
    rounds, rather than per active AP/slot. Unobserved classes retain zero.
    """
    params = scenario["simulation_params"]
    counts = dict.fromkeys(class_architectures(params), 0)
    templates = scenario["subcontrollers_agents"]
    decisions = scenario["decision_times_dict"]
    # Scan the timeline once for every class, without initializing any learner.
    for time, identifiers in decisions.items():
        triggered = set()
        for identifier in identifiers:
            agent = templates.get(identifier)
            if agent is not None and agent.upload_instant == time:
                pair = tuple(agent.MDP_class)
                if pair in counts:
                    triggered.add(pair)
        for pair in triggered:
            counts[pair] += 1

    if params.get("sr_enabled", False):
        channels = validate_sr_parameters(params)
        if (scenario.get("sr_schedule_version") != SR_SCHEDULE_VERSION
                or "sr_aggregation_round_times" not in scenario):
            raise ValueError("Regenerate this scenario with the current SR aggregation schedule")
        rounds = {time for time in scenario["sr_aggregation_round_times"] if time in decisions}
        counts.update(dict.fromkeys(channels, len(rounds) if sr_participation_enabled(scenario) else 0))
    return counts


def median_horizons(horizons_by_seed):
    """Exact per-class medians, including zeros; never round or add an event."""
    if not horizons_by_seed:
        raise ValueError("At least one scenario is required to compute horizon medians")
    samples = list(horizons_by_seed.values())
    classes = tuple(samples[0])
    if not classes or any(set(sample) != set(classes) for sample in samples):
        raise ValueError("Every scenario must contain the same classes, including zero counts")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0
           for sample in samples for value in sample.values()):
        raise ValueError("Triggering-event counts must be nonnegative integers")
    return {key: median(sample[key] for sample in samples) for key in classes}
