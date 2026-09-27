"""Amortized Q-learning for the Cartesian product of STA-to-AP assignments.

Van de Wiele et al., arXiv:2001.08116, equations (3)-(4), Algorithm 2.
The critic maps (state, one-hot assignment) to a scalar. An autoregressive
categorical proposal learns the sampled maximizers, including during exploratory
steps. As in Algorithm 2, replay stores those maximizers at collection time;
learning does not repeat a large action search for every replayed transition.

Local adaptation: use the project's single-step replay, epsilon schedule, and
periodic target network rather than the paper's distributed Q(lambda) learner.
Both critic and proposal are included in parameters shared by RAPSOVA.
"""

from collections import OrderedDict
from numbers import Integral
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl_common import QNetwork, QLearningAgent, ReplayBuffer, Subcontroller


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


class _CUDAGraphCall:
    """Replay fixed-shape tensor work without repeating Python/kernel launches.

    Warm-up/capture never step an optimizer. Their random draws are discarded so
    graph setup does not spend training interactions or advance the caller's RNG.
    Each replay still draws fresh random candidates from the CUDA generator.
    """

    def __init__(self, function, inputs, prepare=None):
        self.inputs = tuple(value.clone() for value in inputs)
        self.signature = None
        self.graph = torch.cuda.CUDAGraph()
        device = inputs[0].device
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    if prepare is not None:
                        prepare()
                    function(*self.inputs)
            current.wait_stream(stream)
            if prepare is not None:
                prepare()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = function(*self.inputs)

    def __call__(self, *inputs):
        for buffer, value in zip(self.inputs, inputs):
            buffer.copy_(value)
        self.graph.replay()
        return self.outputs


class AutoregressiveProposal(nn.Module):
    """mu(a|s) = product_i mu_i(AP_i | s, AP_0, ..., AP_{i-1})."""

    def __init__(self, state_dim, num_stas, num_aps, hidden_dim=64):
        super().__init__()
        self.num_stas, self.num_aps = num_stas, num_aps
        self.hidden_dim = hidden_dim
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim + i * num_aps, num_aps) for i in range(num_stas)
        ])
        # The environment's STA 0 is the LEAST significant base-m digit.
        self.register_buffer('powers', torch.tensor([num_aps ** i for i in range(num_stas)]),
                             persistent=False)

    def decode_actions(self, indices):
        return (indices.long().unsqueeze(-1) // self.powers) % self.num_aps

    def encode_actions(self, assignments):
        return (assignments.long() * self.powers).sum(dim=-1)

    def logits(self, states, actions):
        """Teacher-forced conditional logits, shape (batch, STAs, APs)."""
        features = self.state_encoder(states)
        prefix = F.one_hot(self.decode_actions(actions), self.num_aps).to(features.dtype)
        prefix = prefix.flatten(start_dim=1)
        return torch.stack([
            head(torch.cat((features, prefix[:, :i * self.num_aps]), dim=-1))
            for i, head in enumerate(self.heads)
        ], dim=1)

    def log_prob(self, states, actions):
        chosen = self.decode_actions(actions).unsqueeze(-1)
        return self.logits(states, actions).log_softmax(-1).gather(-1, chosen).squeeze(-1).sum(-1)

    @torch.no_grad()
    def sample(self, states, count):
        """Draw independent joint actions with replacement, without enumeration."""
        count = _positive_integer('count', count)
        features = self.state_encoder(states)
        batch = len(states)
        assignments = torch.empty((batch, count, self.num_stas), dtype=torch.long,
                                  device=states.device)
        prefix = states.new_zeros((batch, count, self.num_stas * self.num_aps))
        for i, head in enumerate(self.heads):
            # Project state features once per state, not once per sampled action.
            logits = F.linear(features, head.weight[:, :self.hidden_dim], head.bias)[:, None, :]
            logits = logits.expand(-1, count, -1)
            if i:
                logits = logits + F.linear(prefix[:, :, :i * self.num_aps],
                                           head.weight[:, self.hidden_dim:])
            chosen = torch.multinomial(logits.softmax(-1).reshape(-1, self.num_aps),
                                       1, replacement=True).reshape(batch, count)
            assignments[:, :, i] = chosen
            prefix[:, :, i * self.num_aps:(i + 1) * self.num_aps] = F.one_hot(chosen, self.num_aps)
        return self.encode_actions(assignments)


class AQL(QNetwork):
    """Scalar critic and learned proposal, saved and uploaded together."""

    def __init__(self, state_dim, num_stas, num_aps):
        super().__init__()
        self.state_dim = _positive_integer('state_dim', state_dim)
        self.num_stas = _positive_integer('num_stas', num_stas)
        self.num_aps = _positive_integer('num_aps', num_aps)
        self.action_space_size = self.num_aps ** self.num_stas
        if self.action_space_size > torch.iinfo(torch.int64).max:
            raise ValueError('Joint action indices must fit in a signed 64-bit integer')
        self.action_dim = self.num_stas * self.num_aps
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1),
        )
        self.proposal = AutoregressiveProposal(self.state_dim, self.num_stas, self.num_aps)

    def decode_actions(self, indices):
        return self.proposal.decode_actions(indices)

    def encode_actions(self, assignments):
        return self.proposal.encode_actions(assignments)

    def action_representation(self, indices):
        return F.one_hot(self.decode_actions(indices), self.num_aps).flatten(start_dim=-2).float()

    def forward(self, states, actions):
        return self.critic(torch.cat((states, actions), dim=-1))


class AQLReplayBuffer(ReplayBuffer):
    """Transitions plus collection-time a*(s) and a*(s'), as in Algorithm 2."""

    def __init__(self, capacity, search):
        super().__init__(capacity)
        self.search = search
        self._searches = OrderedDict()

    @staticmethod
    def _key(state):
        # Equal-valued observations at different times can have different sampled
        # maximizers. Reuse only the exact observation whose search was recorded.
        return id(state)

    def record_best(self, state, action):
        key = self._key(state)
        self._searches[key] = (state, int(action))
        self._searches.move_to_end(key)
        # Enough for current and previous observations in Subcontroller.interact.
        while len(self._searches) > 2:
            self._searches.popitem(last=False)

    def _best(self, state):
        key = self._key(state)
        if key not in self._searches or self._searches[key][0] is not state:
            self.record_best(state, self.search(state))
        return self._searches[key][1]

    def push(self, state, action, reward, next_state, done):
        best = self._best(state)
        next_best = 0 if done else self._best(next_state)
        self.buffer.append((state, action, reward, next_state, done, best, next_best))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        common = self._to_tensors([transition[:5] for transition in transitions])
        best, next_best = zip(*(transition[5:] for transition in transitions))
        return (*common, torch.tensor(best, dtype=torch.long),
                torch.tensor(next_best, dtype=torch.long))


class AQL_Agent(QLearningAgent):
    """AQL with batched sampled search and supervised proposal learning.

    N = M = ceil(|A|/6) by default (minimum one). Explicit positive counts may be
    supplied for a fixed sampling budget when larger action spaces are studied.
    Sampling uses Torch, leaving NumPy's environment/demand RNG untouched.
    """

    architecture = 'AQL'

    def __init__(self, env, initial_parameters, epsilon_start, learning_rate=2e-4,
                 *, num_proposal_samples=None, num_uniform_samples=None,
                 proposal_learning_rate=None, entropy_coefficient=.01,
                 entropy_samples=4, cuda_graphs=True, **kwargs):
        default_count = (env.num_aps ** env.num_stas + 5) // 6
        self.num_proposal_samples = _positive_integer(
            'num_proposal_samples', default_count if num_proposal_samples is None else num_proposal_samples)
        self.num_uniform_samples = _positive_integer(
            'num_uniform_samples', default_count if num_uniform_samples is None else num_uniform_samples)
        self.entropy_samples = _positive_integer('entropy_samples', entropy_samples)
        if not isinstance(cuda_graphs, bool):
            raise ValueError('cuda_graphs must be a boolean')
        self.cuda_graphs = cuda_graphs
        self._cuda_search_call = None
        self._cuda_training_call = None
        if not np.isfinite(entropy_coefficient) or entropy_coefficient < 0:
            raise ValueError('entropy_coefficient must be finite and nonnegative')
        self.entropy_coefficient = float(entropy_coefficient)
        if proposal_learning_rate is None:
            proposal_learning_rate = learning_rate
        for rate in (learning_rate, proposal_learning_rate):
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError('Learning rates must be positive and finite')
        super().__init__(env, initial_parameters, epsilon_start, learning_rate=learning_rate, **kwargs)
        self.optimizer = torch.optim.Adam(self.policy_net.critic.parameters(), lr=learning_rate)
        self.proposal_optimizer = torch.optim.Adam(self.policy_net.proposal.parameters(),
                                                   lr=proposal_learning_rate)
        self.replay_buffer = AQLReplayBuffer(self.replay_buffer.buffer.maxlen, self._best_for_state)
        self.last_losses = None

    def __getstate__(self):
        state = self.__dict__.copy()
        # Graphs own process-local CUDA resources; rebuild them after unpickling.
        state['_cuda_search_call'] = None
        state['_cuda_training_call'] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.cuda_graphs = state.get('cuda_graphs', True)
        self._cuda_search_call = None
        self._cuda_training_call = None

    def _make_network(self):
        return AQL(self.state_dim, self.env.num_stas, self.env.num_aps)

    def _state_tensor(self, state):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError('Invalid state')
        return torch.from_numpy(state).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def sample_candidates(self, states):
        uniform = torch.randint(self.action_space_size,
                                (len(states), self.num_uniform_samples), device=states.device)
        proposal = self.policy_net.proposal.sample(states, self.num_proposal_samples)
        return torch.cat((uniform, proposal), dim=1)

    @torch.no_grad()
    def _search(self, states):
        if self.device.type == 'cuda' and self.cuda_graphs and len(states) == 1:
            signature = (states.shape, states.dtype, self.num_proposal_samples,
                         self.num_uniform_samples)
            if self._cuda_search_call is None or self._cuda_search_call.signature != signature:
                self._cuda_search_call = _CUDAGraphCall(self._search_eager, (states,))
                self._cuda_search_call.signature = signature
            # Return independent outputs; subsequent graph replays reuse buffers.
            return tuple(value.clone() for value in self._cuda_search_call(states))
        return self._search_eager(states)

    @torch.no_grad()
    def _search_eager(self, states):
        candidates = self.sample_candidates(states)
        batch, count = candidates.shape
        repeated_states = states[:, None, :].expand(-1, count, -1).reshape(-1, self.state_dim)
        actions = self.policy_net.action_representation(candidates.reshape(-1))
        values = self.policy_net(repeated_states, actions).reshape(batch, count)
        best = candidates.gather(1, values.argmax(dim=1, keepdim=True)).squeeze(1)
        return best, candidates[:, 0]

    def _best_for_state(self, state):
        return int(self._search(self._state_tensor(state))[0].item())

    def select_action(self, state, exploration=True):
        best, uniform = self._search(self._state_tensor(state))
        if self.device.type == 'cuda':
            best, uniform = torch.stack((best, uniform)).flatten().cpu().tolist()
        else:
            best, uniform = int(best.item()), int(uniform.item())
        self.replay_buffer.record_best(state, best)
        # Always retain the maximizer as the proposal label, even when exploring.
        if random.random() < self.epsilon and exploration:
            return uniform
        return best

    def _selected_action_values(self, states, actions):
        return self.policy_net(states, self.policy_net.action_representation(actions)).squeeze(-1)

    def _proposal_loss(self, states, best_actions):
        proposal = self.policy_net.proposal
        nll = -proposal.log_prob(states, best_actions).mean()
        entropy = nll.new_zeros(())
        entropy_gradient = nll.new_zeros(())
        if self.entropy_coefficient:
            sampled = proposal.sample(states, self.entropy_samples)
            repeated = states[:, None, :].expand(-1, self.entropy_samples, -1).reshape(-1, self.state_dim)
            log_prob = proposal.log_prob(repeated, sampled.reshape(-1))
            entropy = -log_prob.detach().mean()
            # Unbiased score-function gradient of -H(mu) = E_mu[log mu].
            # Teacher-forced entropy on best-action prefixes would be biased.
            entropy_gradient = ((log_prob.detach() + 1) * log_prob).mean()
        loss = nll + self.entropy_coefficient * entropy_gradient
        return loss, nll.detach(), entropy

    def _backward_losses(self, states, actions, rewards, next_states, done, best, next_best):
        """Tensor-only forward/backward work; critic and proposal are independent."""
        with torch.no_grad():
            next_q = self.target_net(next_states,
                                    self.target_net.action_representation(next_best)).squeeze(-1)
            target = rewards + (1 - done) * self.gamma * next_q
        critic_loss = nn.MSELoss()(self._selected_action_values(states, actions), target)
        critic_loss.backward()
        proposal_loss, nll, entropy = self._proposal_loss(states, best)
        proposal_loss.backward()
        return torch.stack((critic_loss.detach(), nll - self.entropy_coefficient * entropy,
                            nll, entropy))

    def _clear_gradients(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.proposal_optimizer.zero_grad(set_to_none=True)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        sample = self._sample_replay()
        if self.device.type == 'cuda' and self.cuda_graphs:
            signature = (self.batch_size, self.gamma, self.entropy_coefficient, self.entropy_samples)
            if self._cuda_training_call is None or self._cuda_training_call.signature != signature:
                self._cuda_training_call = _CUDAGraphCall(self._backward_losses, sample,
                                                        prepare=self._clear_gradients)
                self._cuda_training_call.signature = signature
            # Captured backward overwrites fixed gradient buffers on each replay.
            # Do not set those gradients to None after the graph has been captured.
            losses = self._cuda_training_call(*sample)
        else:
            # Eager backward can allocate new gradient buffers. A later switch
            # back to graphs must capture those buffers afresh.
            self._cuda_training_call = None
            self._clear_gradients()
            losses = self._backward_losses(*sample)
        # Keep Adam and its step counters outside capture: exactly one update per
        # real train_step, using the same optimizers/hyperparameters as eager mode.
        self.optimizer.step()
        self.proposal_optimizer.step()
        # A single device-to-host transfer keeps public metrics as Python floats
        # without synchronizing CUDA separately for each loss value.
        loss_values = losses.cpu().tolist()
        self.last_losses = dict(zip(('critic', 'proposal', 'proposal_nll', 'proposal_entropy'),
                                    loss_values))

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


class AQL_Subcontroller(Subcontroller):
    """RAPSOVA subcontroller sharing both AQL critic and proposal parameters."""

    architecture = 'AQL'
    agent_class = AQL_Agent
