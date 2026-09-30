"""DQN/DQA Q-learning with per-device (InstL) or per-sweep (EpL) updates."""

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .config import DQNConfig
from .dqa_network import StateActionQNetwork
from .experience import Observation, TrainingResult, Transition, observation_array
from .network import QNetwork
from .replay import ReplayBuffer


class InstantDQNAgent:
    """One independent learner, normally shared by all devices of one AP.

    select_action() only chooses an index. The external network adapter applies
    that action, evaluates throughput, and later calls observe() with a complete
    transition for the same device. Neither method advances a physical clock.

    Calls on one instance must be serialized by the caller. To follow Algorithm
    2, finish observe() before selecting for the next device in that AP's sweep.
    The class name is retained for compatibility; config.architecture selects
    either the vector-output DQN or scalar state-action DQA approximator.
    """

    CHECKPOINT_VERSION = 1
    learning_pattern = "InstL"

    def __init__(self, config: DQNConfig | None = None, *, device: str = "cpu") -> None:
        self.config = config if config is not None else DQNConfig()
        self.device = torch.device(device)
        # Create on CPU without resetting any other agent's random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.config.seed)
            network_class = QNetwork if self.config.architecture == 'DQN' else StateActionQNetwork
            online = network_class(self.config)
        self.online_network = online.to(self.device)
        values = self.config.action_values
        self._action_features = (
            torch.linspace(0., 1., self.config.action_count, device=self.device)
            if values is None else (torch.tensor(values, dtype=torch.float32, device=self.device) + 82.) / 72.
        ).reshape(-1, 1)
        self.target_network = deepcopy(self.online_network)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.config.learning_rate,
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False,
        )
        self.replay = ReplayBuffer(
            self.config.replay_capacity, self.config.observation_dim,
            self.config.action_count, seed=self.config.seed + 1,
        )
        self._action_rng = random.Random(self.config.seed)
        self.transition_count = 0
        self.update_count = 0

    @property
    def epsilon(self) -> float:
        return max(
            self.config.epsilon_min,
            self.config.epsilon_start * math.exp(-self.config.epsilon_decay * self.transition_count),
        )

    def q_values(self, observation: Observation) -> np.ndarray:
        """Return one Q-value per action without modifying learning state."""
        state = observation_array(observation, self.config.observation_dim)
        with torch.no_grad():
            values = self._all_action_values(self.online_network,
                                             torch.from_numpy(state).to(self.device).unsqueeze(0))
        result = values.squeeze(0).cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("non-finite Q-values; check input/reward scales")
        return result

    def _all_action_values(self, network: nn.Module, states: torch.Tensor) -> torch.Tensor:
        """Return [batch, actions]; enumerate DQA pairs in one network call."""
        if self.config.architecture == 'DQN':
            return network(states)
        batch, actions = states.shape[0], self.config.action_count
        expanded_states = states[:, None, :].expand(-1, actions, -1)
        expanded_actions = self._action_features[None, :, :].expand(batch, -1, -1)
        return network(expanded_states.reshape(-1, self.config.observation_dim),
                       expanded_actions.reshape(-1, 1)).reshape(batch, actions)

    def _selected_action_values(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Replay predicts only the selected pair for each DQA transition."""
        if self.config.architecture == 'DQN':
            return self.online_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        return self.online_network(states, self._action_features[actions]).squeeze(1)

    def select_action(self, observation: Observation, *, explore: bool = True) -> int:
        """Epsilon-greedy during learning; explore=False gives greedy inference.

        Selecting an action never decays epsilon. Rejected observations also do
        not consume random numbers, which makes integration failures recoverable.
        """
        if not isinstance(explore, bool):
            raise ValueError("explore must be a boolean")
        state = observation_array(observation, self.config.observation_dim)
        if explore and self._action_rng.random() < self.epsilon:
            return self._action_rng.randrange(self.config.action_count)
        return int(np.argmax(self.q_values(state)))

    def observe(self, transition: Transition) -> TrainingResult:
        """Store experience and perform one replay update as soon as possible.

        Before batch_size experiences exist, collect data without optimization.
        Afterwards, every call makes exactly one optimizer step. Epsilon decays
        once per accepted transition; target copies occur every K optimizer steps.
        """
        self.replay.append(transition)
        self.transition_count += 1
        loss, target_synced = self._update_from_replay()
        return TrainingResult(
            loss, self.epsilon, self.transition_count, self.update_count, target_synced,
        )

    def _update_from_replay(self) -> tuple[float | None, bool]:
        """One shared Bellman update, with target copies on optimizer steps."""
        loss: float | None = None
        target_synced = False
        if len(self.replay) >= self.config.batch_size:
            loss = self._train_batch(self.replay.sample(self.config.batch_size))
            self.update_count += 1
            if self.update_count % self.config.target_update_interval == 0:
                self.target_network.load_state_dict(self.online_network.state_dict())
                target_synced = True
        return loss, target_synced

    def _train_batch(self, batch: list[Transition]) -> float:
        states = torch.from_numpy(np.stack([t.state for t in batch])).to(self.device)
        next_states = torch.from_numpy(np.stack([t.next_state for t in batch])).to(self.device)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        terminated = torch.tensor([t.terminated for t in batch], dtype=torch.bool, device=self.device)

        predictions = self._selected_action_values(states, actions)
        with torch.no_grad():
            # Standard DQN: the TARGET network both selects and evaluates max Q.
            # Evaluate only nonterminal next states; terminal transitions have no bootstrap.
            next_values = torch.zeros_like(rewards)
            continuing = ~terminated
            if continuing.any():
                next_values[continuing] = self._all_action_values(
                    self.target_network, next_states[continuing]).max(dim=1).values
            targets = rewards + self.config.discount_factor * next_values
        loss = nn.functional.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite DQN loss; check input/reward scales")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in self.online_network.parameters()
        ):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite gradients; check input/reward scales")
        self.optimizer.step()
        return float(loss.detach().cpu())

    def save(self, path: str | Path) -> None:
        """Save a resumable agent, including replay, optimizer and RNG streams.

        Config retains the architecture and ordered CCA action values used by DQA.
        Network observations, physical clocks and device ordering remain external
        adapter state and are not part of this checkpoint. Legacy checkpoints
        without architecture/action_values fields load as vector-output DQN.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": self.CHECKPOINT_VERSION,
            "learning_pattern": self.learning_pattern,
            "config": asdict(self.config),
            "online_network": self.online_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "replay": self.replay.state_dict(),
            "action_rng": self._action_rng.getstate(),
            "transition_count": self.transition_count,
            "update_count": self.update_count,
            **self._learning_checkpoint(),
        }, destination)

    def _learning_checkpoint(self) -> dict:
        return {}

    def _restore_learning_checkpoint(self, checkpoint: dict) -> None:
        pass

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu") -> "InstantDQNAgent":
        """Restore on CPU or another torch device, using weights_only loading."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != cls.CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        # Older checkpoints were necessarily instant learners.
        pattern = checkpoint.get("learning_pattern", "InstL")
        if pattern != cls.learning_pattern:
            raise ValueError(
                f"cannot load {pattern} checkpoint with {cls.__name__} "
                f"({cls.learning_pattern}); use the matching agent class"
            )
        agent = cls(DQNConfig(**checkpoint["config"]), device=device)
        agent.online_network.load_state_dict(checkpoint["online_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.replay.load_state_dict(checkpoint["replay"])
        agent._action_rng.setstate(checkpoint["action_rng"])
        agent.transition_count = checkpoint["transition_count"]
        agent.update_count = checkpoint["update_count"]
        agent._restore_learning_checkpoint(checkpoint)
        return agent


class EpisodicDQNAgent(InstantDQNAgent):
    """Algorithm 1: collect a full device sweep, then learn once from replay.

    The adapter defines a sweep and calls end_episode() after its final device.
    observe() only stores experiences, so the network and epsilon stay fixed
    throughout that sweep. A completed sweep decays epsilon even during replay
    warm-up. Target-network copies still count actual optimizer steps.
    """

    learning_pattern = "EpL"

    def __init__(self, config: DQNConfig | None = None, *, device: str = "cpu") -> None:
        super().__init__(config, device=device)
        self.episode_count = 0
        self.pending_transitions = 0

    @property
    def epsilon(self) -> float:
        return max(
            self.config.epsilon_min,
            self.config.epsilon_start * math.exp(-self.config.epsilon_decay * self.episode_count),
        )

    def observe(self, transition: Transition) -> TrainingResult:
        """Store one completed experience without optimization or epsilon decay."""
        self.replay.append(transition)
        self.transition_count += 1
        self.pending_transitions += 1
        return TrainingResult(
            None, self.epsilon, self.transition_count, self.update_count, False,
        )

    def end_episode(self) -> TrainingResult:
        """Finish a nonempty sweep with at most one replay update.

        A call with no new experiences is a no-op: it cannot manufacture another
        learning episode from an already completed sweep.
        """
        if not self.pending_transitions:
            return TrainingResult(
                None, self.epsilon, self.transition_count, self.update_count, False,
            )
        loss, target_synced = self._update_from_replay()
        self.episode_count += 1
        self.pending_transitions = 0
        return TrainingResult(
            loss, self.epsilon, self.transition_count, self.update_count, target_synced,
        )

    def _learning_checkpoint(self) -> dict:
        return {
            "episode_count": self.episode_count,
            "pending_transitions": self.pending_transitions,
        }

    def _restore_learning_checkpoint(self, checkpoint: dict) -> None:
        for name in ("episode_count", "pending_transitions"):
            value = checkpoint[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"checkpoint {name} must be a nonnegative integer")
            if value > self.transition_count:
                raise ValueError(f"checkpoint {name} cannot exceed transition_count")
            setattr(self, name, value)
