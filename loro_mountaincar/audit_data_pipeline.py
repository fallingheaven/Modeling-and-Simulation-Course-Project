"""Audit transition semantics used by LLM, random, and on-policy datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np

from dataset_utils import episode_lengths, episode_returns, load_mdp_dataset
from experiment_state import atomic_json
from train import (OFFICIAL_DATA, ExperimentConfig, collect_on_policy_episodes,
                   collect_random_episodes)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/audits/data_pipeline_2026-12-02.json"


def observations_from_replay(actions_by_episode, seed):
    env = gym.make("MountainCar-v0")
    try:
        env.reset(seed=seed)
        poststep = []
        current = []
        for actions in actions_by_episode:
            observation, _ = env.reset()
            for action in actions:
                current.append(np.asarray(observation, dtype=np.float32))
                observation, _, terminated, truncated, _ = env.step(int(action))
                poststep.append(np.asarray(observation, dtype=np.float32))
                if terminated or truncated:
                    break
        return current, poststep
    finally:
        env.close()


def compare_observation_arrays(actual, replayed) -> dict:
    actual = np.asarray(actual)
    replayed = np.asarray(replayed)
    if actual.shape != replayed.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "replay_shape": list(replayed.shape),
            "all_equal": False,
        }
    equal = np.all(actual == replayed, axis=1)
    return {
        "shape_match": True,
        "all_equal": bool(equal.all()),
        "matching_transitions": int(equal.sum()),
        "total_transitions": int(len(equal)),
        "max_abs_difference": float(np.max(np.abs(actual - replayed))),
    }


def episode_actions(dataset) -> list[list[int]]:
    return [
        [int(np.asarray(action).item()) for action in episode.actions]
        for episode in dataset.episodes
    ]


def audit_llm(seed: int) -> dict:
    dataset = load_mdp_dataset(ROOT / OFFICIAL_DATA)
    actions = episode_actions(dataset)
    current, poststep = observations_from_replay(actions, seed)
    actual = np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes]
    )
    return {
        "episodes": len(dataset.episodes),
        "transitions": dataset.transition_count,
        "lengths": Counter(episode_lengths(dataset)),
        "returns": Counter(episode_returns(dataset)),
        "action_counts": dict(sorted(Counter(
            action for episode in actions for action in episode
        ).items())),
        "terminated_episodes": int(sum(
            bool(episode.terminated) for episode in dataset.episodes
        )),
        "current_state": compare_observation_arrays(actual, current),
        "poststep_state": compare_observation_arrays(actual, poststep),
    }


def audit_random(seed: int) -> dict:
    cfg = ExperimentConfig(
        seed=seed,
        pretrain_episodes=1,
        max_episode_len=30,
        batch_size=8,
        device="cpu",
        data_path=str(ROOT / OFFICIAL_DATA),
    )
    dataset, returns = collect_random_episodes(cfg, seed, 1)
    actions = episode_actions(dataset)
    current, poststep = observations_from_replay(actions, seed)
    actual = np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes]
    )
    return {
        "episodes": len(dataset.episodes),
        "transitions": dataset.transition_count,
        "episode_returns": returns,
        "terminated_episodes": int(sum(
            bool(episode.terminated) for episode in dataset.episodes
        )),
        "current_state": compare_observation_arrays(actual, current),
        "poststep_state": compare_observation_arrays(actual, poststep),
    }


def audit_on_policy(seed: int) -> dict:
    cfg = ExperimentConfig(
        seed=seed,
        pretrain_episodes=1,
        max_episode_len=30,
        batch_size=8,
        device="cpu",
        data_path=str(ROOT / OFFICIAL_DATA),
    )
    dataset, returns = collect_on_policy_episodes(cfg, seed)
    actions = episode_actions(dataset)
    current, poststep = observations_from_replay(actions, seed)
    actual = np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes]
    )
    return {
        "episodes": len(dataset.episodes),
        "transitions": dataset.transition_count,
        "episode_returns": returns,
        "terminated_episodes": int(sum(
            bool(episode.terminated) for episode in dataset.episodes
        )),
        "current_state": compare_observation_arrays(actual, current),
        "poststep_state": compare_observation_arrays(actual, poststep),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = {
        "seed": args.seed,
        "llm": audit_llm(args.seed),
        "random": audit_random(args.seed),
        "on_policy": audit_on_policy(args.seed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
