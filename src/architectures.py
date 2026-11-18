"""Select matching networks, agents, and subcontrollers for an experiment."""

from numbers import Integral

from DQA_architecture import DQA, DQA_Agent, DQA_Subcontroller
from DQN_architecture import DQN, DQN_Agent, DQN_Subcontroller
from AQL_architecture import AQL, AQL_Agent, AQL_Subcontroller


def normalize_architecture(name):
    if not isinstance(name, str) or name.upper() not in ('DQA', 'DQN', 'AQL'):
        raise ValueError("architecture must be 'DQA', 'DQN', or 'AQL'")
    return name.upper()


def normalize_architecture_mode(name):
    """RAPSOVA selects per class; concrete names force one architecture."""
    if isinstance(name, str) and name.upper() == 'RAPSOVA':
        return 'RAPSOVA'
    return normalize_architecture(name)


def class_architectures(simulation_params, architecture=None):
    """Map (STA count, AP count) to the model used for its m**n actions.

    DQN: cardinality <= zeta_small; DQA: zeta_small < cardinality <=
    zeta_high; AQL: cardinality > zeta_high. Explicit DQA/DQN/AQL overrides
    remain available for controlled comparisons and previously saved scenarios.
    """
    mode = normalize_architecture_mode(
        simulation_params.get('architecture', 'RAPSOVA') if architecture is None else architecture
    )
    small = simulation_params.get('zeta_small', 2**5)
    high = simulation_params.get('zeta_high', 3**5)
    if (any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
            for v in (small, high)) or small > high):
        raise ValueError('Architecture thresholds must be integers with 1 <= zeta_small <= zeta_high')
    capacity = simulation_params['controller_capacity']
    if len(capacity) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 2
                                 for v in capacity):
        raise ValueError('controller_capacity must contain two integers >= 2')
    selected = {}
    for n in range(2, capacity[0] + 1):
        for m in range(2, capacity[1] + 1):
            selected[n, m] = (mode if mode != 'RAPSOVA' else
                              'DQN' if m**n <= small else
                              'DQA' if m**n <= high else 'AQL')
    return selected


def architecture_classes(name='DQA'):
    """Return (network class, agent class, subcontroller class)."""
    return {
        'DQA': (DQA, DQA_Agent, DQA_Subcontroller),
        'DQN': (DQN, DQN_Agent, DQN_Subcontroller),
        'AQL': (AQL, AQL_Agent, AQL_Subcontroller),
    }[normalize_architecture(name)]


def make_q_network(num_stas, num_aps, architecture='DQA'):
    architecture = normalize_architecture(architecture)
    network_class, _, _ = architecture_classes(architecture)
    state_dim = num_stas * num_aps + num_stas + num_aps
    if architecture == 'AQL':
        return network_class(state_dim, num_stas, num_aps)
    action_dim = num_stas * num_aps if architecture == 'DQA' else num_aps ** num_stas
    return network_class(state_dim, action_dim)


def convert_subcontroller(template, architecture):
    """Reuse a scenario's schedule with a fresh controller of another architecture."""
    _, _, controller_class = architecture_classes(architecture)
    if isinstance(template, controller_class):
        return template
    return controller_class(
        identifier=template.identifier, first_decision_time=template.first_decision_time,
        upload_instant=template.upload_instant, controlled_stas=template.controlled_stas,
        controlled_aps=template.controlled_aps, n_interactions=template.n_interactions,
        omega=template.omega, episode_length=template.episode_length,
    )
