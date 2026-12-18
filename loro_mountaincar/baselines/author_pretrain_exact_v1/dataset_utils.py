"""Dataset parsing and authors' episode-selection behavior."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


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
