"""Shared infrastructure for DQA, vanilla DQN, and AQL."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy
from collections import deque
from numbers import Integral
from tqdm.auto import tqdm
from pymle.models import OrnsteinUhlenbeck
from pymle.sim.Simulator1D import Simulator1D

from cluster_environment import Cluster_Environment


def resolve_device(device='cpu'):
    """Resolve an explicit CPU/CUDA device, or select one with ``'auto'``.

    Explicit CUDA requests fail instead of silently falling back to CPU. CUDA
    devices include their index so cached tensors can compare their placement
    with the agent's device without repeated transfers.
    """
    if isinstance(device, str) and device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not isinstance(device, (str, torch.device)):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', 'cuda:N', or a torch.device")
    try:
        device = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("device must be 'auto', 'cpu', 'cuda', 'cuda:N', or a torch.device") from error
    if device.type == 'cpu':
        return torch.device('cpu')
    if device.type != 'cuda':
        raise ValueError(f"Unsupported device {device!s}; choose CPU or CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch "
            "build and check the NVIDIA driver, or use device='cpu' or device='auto'."
        )
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable; found {torch.cuda.device_count()} device(s)")
    return torch.device('cuda', index)


class ReplayBuffer:
    """
    Experience replay buffer to store transitions.
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return self._to_tensors(random.sample(self.buffer, batch_size))

    @staticmethod
    def _to_tensors(transitions):
        """Convert the common five transition fields without extra RNG draws."""
        state, action, reward, next_state, done = zip(*transitions)

        # Stack through NumPy first. Constructing a tensor directly from a
        # list/tuple of NumPy arrays is substantially slower in PyTorch.
        state = torch.from_numpy(np.stack(state).astype(np.float32, copy=False))
        action = torch.from_numpy(np.asarray(action, dtype=np.int64))
        reward = torch.from_numpy(np.asarray(reward, dtype=np.float32))
        next_state = torch.from_numpy(
            np.stack(next_state).astype(np.float32, copy=False)
        )
        done = torch.from_numpy(np.asarray(done, dtype=np.float32))

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)
    

class QNetwork(nn.Module):
    """Shared parameter-copy interface used by the Q-network architectures."""
    def get_parameters(self):
        """
        Return independent CPU parameters for portable checkpoints and uploads.
        """
        state = self.state_dict()
        parameters = copy.copy(state)
        for name, value in state.items():
            parameters[name] = (value.detach().to(device='cpu', copy=True)
                                if isinstance(value, torch.Tensor) else copy.deepcopy(value))
        if hasattr(state, '_metadata'):
            parameters._metadata = copy.deepcopy(state._metadata)
        return parameters
    
    def update_parameters(self, parameters, strict=True):
        """
        Updates the agent's parameters.

        Parameters
        ----------
        parameters : dict or nn.Module
            The new parameters. This can either be:
            - a state_dict
            - another PyTorch model.

        strict : bool
            Whether the keys in parameters must exactly match the agent's keys.
        """
        if isinstance(parameters, nn.Module):
            parameters = parameters.state_dict()

        self.load_state_dict(copy.deepcopy(parameters), strict=strict)

        return self
    

class QLearningAgent:
    """
    Shared replay, epsilon-greedy, target-network and training logic.
    """
    def __init__(self, 
                 env, 
                 initial_parameters,
                 epsilon_start,
                 learning_rate=1e-3, 
                 gamma=0.99, 
                 buffer_capacity=100,
                 batch_size=50,  
                 epsilon_end=0.1, 
                 epsilon_decay=0.999,
                 target_update_freq=100,
                 device='cpu'):
        self.env = env
        self.device = resolve_device(device)
        self.state_dim = env.num_stas*env.num_aps + env.num_stas + env.num_aps
        self.action_space_size = env.num_aps ** env.num_stas
        self.action_dim = env.num_aps * env.num_stas  # Flattened action matrix size
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.step_count = 0
        
        # Initialize networks
        self.policy_net = self._make_network().to(self.device)
        self.target_net = self._make_network().to(self.device)
        self.policy_net.update_parameters(initial_parameters)
        self.target_net.update_parameters(initial_parameters)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def get_parameters(self):
        return self.policy_net.get_parameters()

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Agents saved before device selection used CPU tensors throughout.
        if 'device' not in state:
            self.device = next(self.policy_net.parameters()).device

    def select_action(self, state, exploration = True):
        """
        Select action index using epsilon-greedy policy.
        """
        if random.random() < self.epsilon and exploration:
            return random.randint(0, self.action_space_size - 1)

        state = np.asarray(state, dtype=np.float32)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            raise ValueError("Invalid state")
        state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            return int(self._all_action_values(self.policy_net, state_tensor).argmax(dim=1).item())

    def _make_network(self):
        raise NotImplementedError

    def _all_action_values(self, network, states):
        raise NotImplementedError

    def _selected_action_values(self, states, actions):
        raise NotImplementedError

    def _sample_replay(self):
        """Keep replay storage on CPU and move every sampled field together."""
        return tuple(tensor.to(self.device)
                     for tensor in self.replay_buffer.sample(self.batch_size))

    def train_step(self):
        """
        Perform one training step.
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        state, action, reward, next_state, done = self._sample_replay()

        # Compute target Q-values
        with torch.no_grad():
            max_q_next = self._all_action_values(self.target_net, next_state).max(dim=1).values
            target = reward + (1 - done) * self.gamma * max_q_next

        q_values = self._selected_action_values(state, action)

        # Compute loss
        loss = nn.MSELoss()(q_values, target)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, num_episodes, max_steps=100, *, decision_times, verbose=True, progress=False,
              simulation_duration=None):
        """Train in a fixed cluster on a generated physical timeline.

        Supply num_episodes * max_steps + 1 times, including the final next-state
        observation. Episodes are reporting windows in a continuing MDP: neither
        time, motion nor associations reset at their boundaries. The initial
        association is cleared once, and replay/epsilon updates use train_step.
        progress displays a notebook-aware bar over training interactions.
        """
        for value in (num_episodes, max_steps):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError('num_episodes and max_steps must be positive integers')
        times = np.asarray(decision_times, dtype=float)
        if (times.shape != (num_episodes * max_steps + 1,)
                or not np.isfinite(times).all() or times[0] < 0
                or np.any(np.diff(times) <= 0)):
            raise ValueError('decision_times must contain N+1 strictly increasing finite times for N interactions')
        episode_rewards = []
        from scenario_duration import limit_decision_times
        times = limit_decision_times(times, simulation_duration)
        state = self.env.reset(times[0])
        self.training_times = times.copy()
        self.partial_episode_reward = 0.
        with tqdm(total=len(times)-1, desc=f'{self.architecture} training',
                  unit='step', disable=not progress, dynamic_ncols=True) as bar:
            for episode in range(num_episodes):
                if episode * max_steps >= len(times)-1:
                    break
                total_reward = 0
                for step in range(max_steps):
                    index = episode * max_steps + step
                    if index >= len(times)-1:
                        break
                    action = self.select_action(state)
                    reward = self.env.step(action, times[index])
                    next_state = self.env._get_state(times[index + 1])
                    self.replay_buffer.push(state, action, reward, next_state, False)
                    self.train_step()
                    state = next_state
                    total_reward += reward
                    bar.update(1)
                if (episode+1) * max_steps > len(times)-1:
                    self.partial_episode_reward = float(total_reward)
                    break
                episode_rewards.append(total_reward)
                bar.set_postfix(episode=f'{episode + 1}/{num_episodes}',
                                reward=f'{total_reward:.2f}', epsilon=f'{self.epsilon:.3f}', refresh=False)
                if verbose:
                    message = f"Episode {episode + 1}/{num_episodes}, Total Reward: {total_reward:.2f}, Epsilon: {self.epsilon:.3f}"
                    if progress:
                        bar.write(message)
                    else:
                        print(message)
        self.training_end_time = float(times[-1])
        return episode_rewards 
    

class Subcontroller:
    """Architecture-independent cluster interactions and collaboration history."""
    agent_class = None

    def __init__(
            self,
            identifier,
            first_decision_time, 
            upload_instant,
            controlled_stas,
            controlled_aps,
            n_interactions,
            omega = 1,
            episode_length = 100
            ):
        self.identifier = identifier
        self.controlled_stas = controlled_stas
        self.controlled_aps = controlled_aps
        self.first_decision_time = first_decision_time
        self.upload_instant = upload_instant
        self.MDP_class = (len(controlled_stas), len(controlled_aps))
        self.n_interactions = n_interactions
        self.episode_length = episode_length
        self.n_episodes = n_interactions // episode_length
        self.omega = omega
        
        self.current_episode_rewards = []
        self.cumulative_rewards_history = []
        self.rewards_history = []
        self.experience_sample = None

        self.local_environment = None
        self.agent = None
        self.associated_values = None
        
        self.Xi = None
        self.initial_diffusion_parameters = [.1, 1000, 10, 800] # to be calibrated later
        self.diffusion_parameters = None
        self.approximated_cumulative_rewards = None

    def initialize(self, global_update, STAs_dict, APs_dict, *, device='cpu'):
        model_parameters = global_update[0][0]
        epsilon_start = global_update[0][1]
        stats = global_update[3]
        self.local_environment = Cluster_Environment([STAs_dict[sta_id] for sta_id in self.controlled_stas], 
                                                     [APs_dict[ap_id] for ap_id in self.controlled_aps])
        self.agent = self.agent_class(self.local_environment, model_parameters, epsilon_start, device=device)
        self.associated_values = [global_update[1], global_update[2]]

    def initialize_approx(self, global_update, STAs_dict, APs_dict, Xi):
        self.Xi = Xi
        self.cumulative_rewards_history = []
        self.rewards_history = []
        model_parameters = global_update[0][0]
        epsilon_start = global_update[0][1]
        stats = global_update[3]
        #As defined in the QDBMS class, the elements of stats are: mean, max, init, min
        if stats[0] == 0: #i.e. the agent is the first to come
            self.diffusion_parameters = self.initial_diffusion_parameters
        else:
            self.diffusion_parameters = np.array(stats[:3]+[1]) @ self.Xi

        self.local_environment = Cluster_Environment([STAs_dict[sta_id] for sta_id in self.controlled_stas], 
                                                     [APs_dict[ap_id] for ap_id in self.controlled_aps])
        self.agent = self.agent_class(self.local_environment, model_parameters, epsilon_start)
        self.associated_values = [global_update[1], global_update[2]]

        OU_model = OrnsteinUhlenbeck()
        OU_model.params = self.diffusion_parameters[:3]
        self.approximated_cumulative_rewards = Simulator1D(S0=self.diffusion_parameters[-1], 
                                                           M=self.n_episodes, 
                                                           dt=1, 
                                                           model=OU_model).sim_path().flatten()

    def interact(self, decision_time):
        state = self.local_environment._get_state(decision_time)
        action = self.agent.select_action(state)
        reward = self.local_environment.step(action, decision_time)
        self.current_episode_rewards.append(reward)
        self.rewards_history.append(reward)
        if not self.experience_sample:
            self.experience_sample = [state, action, reward, None]
            return None
        self.experience_sample[-1] = state
        self.agent.replay_buffer.push(self.experience_sample[0], 
                                          self.experience_sample[1], 
                                          self.experience_sample[2], 
                                          self.experience_sample[3], 
                                          False)
        self.experience_sample = [state, action, reward, None].copy()
        self.agent.train_step()
        if len(self.current_episode_rewards) == self.episode_length:
            self.cumulative_rewards_history.append(np.sum(self.current_episode_rewards))
            self.current_episode_rewards = []
    
    def interact_approx(self, decision_time):
        reward = self.approximated_cumulative_rewards[len(self.cumulative_rewards_history)] / self.episode_length
        self.current_episode_rewards.append(reward)
        self.rewards_history.append(reward)

        if len(self.current_episode_rewards) == self.episode_length:
            self.cumulative_rewards_history.append(np.sum(self.current_episode_rewards))
            self.current_episode_rewards = []
    
    def compute_associated_value_strategy_2(self, omega=0):
        """Mean cumulative reward of completed local episodes only.

        ``omega`` is retained for compatibility with existing callers; it no
        longer affects quality. Inherited quality and partial episodes are
        excluded. A controller without completed episodes has quality zero.
        """
        if not len(self.cumulative_rewards_history):
            return 0.0
        return float(np.mean(self.cumulative_rewards_history))
    
    def upload_condition_strategy_2(self, associated_value, threshold, omega=0):
        return self.compute_associated_value_strategy_2(omega) - associated_value > threshold
    
    def get_local_update(self, omega=0):
        model_parameters = copy.deepcopy(self.agent.get_parameters()), self.agent.epsilon
        # Retain cumulative training metadata independently of local quality.
        training_interactions = self.associated_values[0] + len(self.rewards_history)
        reward_quality = self.compute_associated_value_strategy_2(omega)
    
        stats = [np.mean(self.cumulative_rewards_history),
                 max(self.cumulative_rewards_history),
                 self.cumulative_rewards_history[-1],
                 min(self.cumulative_rewards_history)] if len(self.cumulative_rewards_history) else [0]*4
        
        return [model_parameters,
                training_interactions,
                reward_quality,
                stats]

    def __setstate__(self, state):
        # Old scenario/result pickles used DQN_agent for the historical DQA agent.
        if 'agent' not in state:
            state['agent'] = state.pop('DQN_agent', None)
        self.__dict__.update(state)

    @property
    def DQN_agent(self):
        """Compatibility alias; use agent in new code."""
        return self.agent

    @DQN_agent.setter
    def DQN_agent(self, value):
        self.agent = value
