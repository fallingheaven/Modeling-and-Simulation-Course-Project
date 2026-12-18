"""Dataset parsing, transition construction, and author selection behavior."""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


TRANSITION_FORMATS = ("standard", "author_shift")


@dataclass(frozen=True)
class TransitionCorpus:
    """The two observation sequences belonging to one fixed action corpus.

    ``observations`` stores the action-time states ``s_t`` and
    ``next_observations`` stores the post-action states ``s_(t+1)``.  Actions,
    rewards, and terminals are shared by both representations so constructing
    either dataset cannot silently change the trajectories.
    """

    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray

    def __post_init__(self) -> None:
        observations = np.asarray(self.observations, dtype=np.float32)
        next_observations = np.asarray(self.next_observations, dtype=np.float32)
        actions = np.asarray(self.actions)
        rewards = np.asarray(self.rewards, dtype=np.float32)
        terminals = np.asarray(self.terminals, dtype=np.float32)

        if observations.ndim != 2 or next_observations.ndim != 2:
            raise ValueError("Transition observations must be two-dimensional")
        if observations.shape != next_observations.shape:
            raise ValueError(
                "Current and next observation arrays must have identical shapes"
            )
        count = len(observations)
        if count == 0:
            raise ValueError("A transition corpus cannot be empty")
        for name, values in (
            ("actions", actions),
            ("rewards", rewards),
            ("terminals", terminals),
        ):
            if len(values) != count:
                raise ValueError(
                    f"{name} has {len(values)} values for {count} transitions"
                )
        if not np.isin(terminals, (0.0, 1.0)).all():
            raise ValueError("Terminal flags must contain only 0 and 1")
        if terminals[-1] != 1.0:
            raise ValueError("The final transition must terminate an episode")

        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "next_observations", next_observations)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "terminals", terminals)

    @property
    def transition_count(self) -> int:
        return len(self.actions)

    @property
    def episode_lengths(self) -> list[int]:
        boundaries = np.flatnonzero(self.terminals == 1.0) + 1
        return np.diff(np.concatenate(([0], boundaries))).astype(int).tolist()


def load_mdp_dataset(path: str | Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. See data/README.md for the official "
            "MountainCar file or run collect_llm_data.py."
        )
    with path.open("rb") as stream:
        dataset = pickle.load(stream)
    if not hasattr(dataset, "episodes"):
        raise TypeError(f"Expected a d3rlpy MDPDataset, got {type(dataset)!r}")
    return dataset


def episode_returns(dataset: Any) -> list[float]:
    return [float(np.sum(episode.rewards)) for episode in dataset.episodes]


def episode_lengths(dataset: Any) -> list[int]:
    return [int(len(episode.rewards)) for episode in dataset.episodes]


def transition_corpus_from_author_dataset(
    dataset: Any, seed: int, env_id: str = "MountainCar-v0"
) -> TransitionCorpus:
    """Recover action-time states for a corpus that stores post-step states.

    The released LLM and random datasets contain ``s_(t+1)`` in
    ``episode.observations``.  MountainCar is deterministic once its reset and
    actions are fixed, so replay reconstructs the corresponding ``s_t`` without
    changing any action, reward, terminal, or episode boundary.
    """
    import gymnasium as gym

    current_states: list[np.ndarray] = []
    stored_next_states: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminals: list[int] = []
    env = gym.make(env_id)
    try:
        env.reset(seed=seed)
        for episode_index, episode in enumerate(dataset.episodes):
            observation, _ = env.reset()
            episode_actions = np.asarray(episode.actions).reshape(-1)
            episode_rewards = np.asarray(episode.rewards).reshape(-1)
            episode_next = np.asarray(
                episode.observations, dtype=np.float32
            )
            if not (
                len(episode_actions)
                == len(episode_rewards)
                == len(episode_next)
            ):
                raise ValueError(
                    f"Episode {episode_index} arrays have inconsistent lengths"
                )
            if len(episode_actions) == 0:
                raise ValueError(f"Episode {episode_index} is empty")

            replayed_next: list[np.ndarray] = []
            for action_index, action in enumerate(episode_actions):
                current_states.append(np.asarray(observation, dtype=np.float32))
                actions.append(int(action))
                rewards.append(float(episode_rewards[action_index]))
                observation, _, _, _, _ = env.step(int(action))
                replayed_next.append(np.asarray(observation, dtype=np.float32))
            replayed_next_array = np.asarray(replayed_next, dtype=np.float32)
            if not np.array_equal(replayed_next_array, episode_next):
                difference = float(
                    np.max(np.abs(replayed_next_array - episode_next))
                )
                raise ValueError(
                    f"Episode {episode_index} post-step replay mismatch; "
                    f"max absolute difference={difference}"
                )
            stored_next_states.extend(replayed_next)
            terminals.extend([0] * (len(episode_actions) - 1) + [1])
    finally:
        env.close()

    return TransitionCorpus(
        observations=np.asarray(current_states, dtype=np.float32),
        next_observations=np.asarray(stored_next_states, dtype=np.float32),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=np.float32),
    )


def _build_mdp_dataset(
    observations: np.ndarray, corpus: TransitionCorpus
) -> Any:
    import d3rlpy

    return d3rlpy.dataset.MDPDataset(
        observations=observations,
        actions=corpus.actions,
        rewards=corpus.rewards,
        terminals=corpus.terminals,
    )


def build_standard_dataset(corpus: TransitionCorpus) -> Any:
    """Build ``(s_t, a_t, r_t, s_(t+1))`` transitions for d3rlpy."""
    return _build_mdp_dataset(corpus.observations, corpus)


def build_author_shift_dataset(corpus: TransitionCorpus) -> Any:
    """Feed the authors' original post-step array order to d3rlpy.

    d3rlpy interprets fields as action-time states.  Supplying the post-step
    array therefore reproduces the authors' one-step-shifted transitions
    ``(s_(t+1), a_t, r_t, s_(t+2))`` at episode-internal positions.
    """
    return _build_mdp_dataset(corpus.next_observations, corpus)


def build_transition_dataset(corpus: TransitionCorpus, fmt: str) -> Any:
    if fmt == "standard":
        return build_standard_dataset(corpus)
    if fmt == "author_shift":
        return build_author_shift_dataset(corpus)
    raise ValueError(
        f"Unknown transition format {fmt!r}; expected one of {TRANSITION_FORMATS}"
    )


def transition_corpus_sha256(corpus: TransitionCorpus) -> str:
    """Hash every shared and representation-specific corpus array."""
    digest = hashlib.sha256()
    for name in (
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminals",
    ):
        values = np.ascontiguousarray(getattr(corpus, name))
        digest.update(name.encode("ascii"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def select_first_episodes(dataset: Any, n_episodes: int) -> Any:
    """Reproduce pretrain_from_llm.get_new_dataset.

    The authors flatten the first n episodes and mark only each episode's final
    transition as terminal. This deliberately ignores the terminal flags stored
    in the source dataset.
    """
    import d3rlpy

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminals: list[int] = []

    for episode in dataset.episodes[:n_episodes]:
        observations.extend(
            np.asarray(observation) for observation in episode.observations
        )
        actions.extend(int(np.asarray(action).item()) for action in episode.actions)
        rewards.extend(float(np.asarray(reward).item()) for reward in episode.rewards)
        rewards_in_episode = episode.rewards
        terminals.extend([0] * (len(rewards_in_episode) - 1) + [1])

    if not observations:
        raise ValueError("The selected dataset has no transitions.")

    return d3rlpy.dataset.MDPDataset(
        observations=np.asarray(observations),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminals=np.asarray(terminals),
    )
