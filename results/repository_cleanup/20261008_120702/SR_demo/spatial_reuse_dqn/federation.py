"""Synchronous, equally weighted model averaging for the independent SR toy."""

import torch


def _compatible_states(agents):
    if not agents:
        raise ValueError('Federation requires at least one AP agent')
    reference = agents[0]
    signature = ('architecture', 'observation_dim', 'action_count', 'hidden_sizes')
    states = []
    for agent in agents:
        if (any(getattr(agent.config, key) != getattr(reference.config, key) for key in signature)
                or not torch.equal(agent._action_features.detach().cpu(),
                                   reference._action_features.detach().cpu())):
            raise ValueError('Federated APs must share architecture, state size and ordered CCA actions')
        state = {key: value.detach().cpu().clone()
                 for key, value in agent.online_network.state_dict().items()}
        if states and (state.keys() != states[0].keys() or any(
                value.shape != states[0][key].shape or value.dtype != states[0][key].dtype
                for key, value in state.items())):
            raise ValueError('Federated model tensors must have matching shapes and dtypes')
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError('Federated model tensors must be finite')
        states.append(state)
    return states


def _broadcast(agents, state):
    for agent in agents:
        agent.online_network.load_state_dict(state)
        agent.target_network.load_state_dict(state)
        # Copy values into the existing parameters: optimizer parameter references,
        # local Adam moments, replay, counters and random streams remain intact.


def initialize_common_model(agents):
    """Start every client from AP 0's model, without an upload or a training step."""
    states = _compatible_states(agents)
    _broadcast(agents, states[0])


def average_local_models(agents):
    """Upload online models, average equally, and broadcast to online/target nets.

    Every AP participates, including an AP with no associated STAs. Communication
    has zero simulated delay/cost. Only online model weights/buffers are uploaded;
    targets are synchronized to the received global model rather than averaged
    separately. Local replay, optimizer state, RNGs and learning clocks are not
    uploaded, reset or advanced. Nonfloating buffers must agree across clients.
    Compatibility and finite values are checked before any model is modified.
    """
    states = _compatible_states(agents)
    average = {}
    with torch.no_grad():
        for key, value in states[0].items():
            if value.is_floating_point() or value.is_complex():
                average[key] = torch.stack([state[key] for state in states]).mean(dim=0)
                if not torch.isfinite(average[key]).all():
                    raise ValueError('Federated average is nonfinite')
            else:
                if any(not torch.equal(value, state[key]) for state in states[1:]):
                    raise ValueError('Nonfloating model buffers must agree across federated APs')
                average[key] = value.clone()
        _broadcast(agents, average)
    return {
        'participants': len(agents),
        'model_bytes': sum(value.numel() * value.element_size() for value in average.values()),
    }
