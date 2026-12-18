"""Reproduce the MountainCar LORO experiment from the paper's released code."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from dataset_utils import episode_returns, load_mdp_dataset, select_first_episodes


OFFICIAL_DATA = (
    "data/MountainCar_Qwen2.5-7B-Instruct_Neps_30_20250415095844.pkl"
)


@dataclass
class ExperimentConfig:
    """Defaults follow the paper and released MountainCar configuration."""

    method: str = "loro"
    env_id: str = "MountainCar-v0"
    episodes: int = 300
    pretrain_episodes: int = 10
    pretrain_steps: int = 1000
    pretrain_steps_per_epoch: int = 200
    max_episode_len: int = 200
    batch_size: int = 256
    buffer_size: int = 100_000
    epsilon: float = 0.1
    gamma: float = 0.99
    learning_rate: float = 5e-5
    pretrain_target_update_interval: int = 200
    online_target_update_interval: int = 1000
    evaluation_trials: int = 1
    seed: int = 42069
    runs: int = 5
    independent_seeds: bool = False
    device: str = "auto"
    data_path: str = OFFICIAL_DATA
    output_dir: str = "outputs"


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return "cuda:0"
    return requested


def seed_everything(seed: int) -> None:
    import d3rlpy

    d3rlpy.seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def double_dqn_config(
    cfg: ExperimentConfig, target_update_interval: int
) -> Any:
    import d3rlpy

    return d3rlpy.algos.DoubleDQNConfig(
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        target_update_interval=target_update_interval,
    )


def pretrain_ddqn(dataset: Any, cfg: ExperimentConfig, device: str) -> Any:
    algo = double_dqn_config(
        cfg, cfg.pretrain_target_update_interval
    ).create(device=device)
    algo.fit(
        dataset,
        n_steps=cfg.pretrain_steps,
        n_steps_per_epoch=cfg.pretrain_steps_per_epoch,
    )
    return algo


def evaluate_policy(
    algo: Any, env: gym.Env, max_episode_len: int, seed: int | None = None
) -> float:
    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    for _ in range(max_episode_len):
        action = int(algo.predict(np.expand_dims(observation, axis=0))[0])
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break
    return total_reward


def collect_random_episodes(
    cfg: ExperimentConfig, seed: int, n_episodes: int
) -> tuple[Any, list[float]]:
    """Collect the random-pretrain control used in the paper's ablation."""
    import d3rlpy

    env = gym.make(cfg.env_id)
    env.reset(seed=seed)
    transitions: list[dict[str, np.ndarray | float | int]] = []
    random_returns: list[float] = []
    for _ in range(n_episodes):
        observation, _ = env.reset()
        episode_return = 0.0
        for step in range(cfg.max_episode_len):
            action = int(env.action_space.sample())
            next_observation, reward, terminated, truncated, _ = env.step(action)
            # The released on-policy experiment appends next_observation here.
            transitions.append(
                {
                    "observation": np.asarray(next_observation, dtype=np.float32),
                    "action": action,
                    "reward": float(reward),
                    "terminal": int(terminated or truncated or step + 1 >= cfg.max_episode_len),
                }
            )
            episode_return += float(reward)
            if terminated or truncated or step + 1 >= cfg.max_episode_len:
                break
        random_returns.append(episode_return)
    env.close()

    observations = np.asarray([item["observation"] for item in transitions])
    actions = np.asarray([item["action"] for item in transitions])
    rewards = np.asarray([item["reward"] for item in transitions])
    terminals = np.asarray([item["terminal"] for item in transitions])
    dataset = d3rlpy.dataset.MDPDataset(
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminals=terminals,
    )
    return dataset, random_returns


def online_training(
    algo: Any,
    cfg: ExperimentConfig,
    seed: int,
    device: str,
    warm_start_episodes: int = 0,
    offline_episodes: list[Any] | None = None,
    env: gym.Env | None = None,
    eval_env: gym.Env | None = None,
) -> list[float]:
    """Online fine-tuning and one greedy evaluation after every episode."""
    import d3rlpy

    owns_env = env is None
    if env is None:
        env = gym.make(cfg.env_id)
        eval_env = gym.make(cfg.env_id)
        d3rlpy.envs.seed_env(env, seed)
        d3rlpy.envs.seed_env(eval_env, seed + 1)
    assert eval_env is not None

    buffer = d3rlpy.dataset.ReplayBuffer(
        buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size),
        env=env,
    )
    if offline_episodes:
        for episode in offline_episodes:
            buffer.append_episode(episode)

    explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
    n_online_episodes = cfg.episodes - warm_start_episodes
    rewards: list[float] = []
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    for _ in range(n_online_episodes):
        algo.fit_online(
            env=env,
            buffer=buffer,
            explorer=explorer,
            n_steps=cfg.max_episode_len,
            experiment_name=f"{timestamp}_online_training",
            with_timestamp=False,
        )
        rewards.append(
            float(
                np.mean(
                    [
                        evaluate_policy(
                            algo,
                            eval_env,
                            cfg.max_episode_len,
                        )
                        for trial in range(cfg.evaluation_trials)
                    ]
                )
            )
        )
    if owns_env:
        env.close()
        eval_env.close()
    return rewards


def run_once(
    cfg: ExperimentConfig,
    run_index: int,
    shared_algo: Any | None = None,
    source_dataset: Any | None = None,
    env_pair: tuple[gym.Env, gym.Env] | None = None,
) -> pd.DataFrame:
    seed = cfg.seed + run_index
    device = resolve_device(cfg.device)
    needs_llm_data = cfg.method in {"loro", "llm-only", "loro-mix"}
    if source_dataset is None and needs_llm_data:
        source_dataset = load_mdp_dataset(cfg.data_path)
    source_returns = episode_returns(source_dataset) if source_dataset else []
    llm_returns = source_returns[: cfg.pretrain_episodes]
    if shared_algo is None:
        seed_everything(seed)

    rows: list[dict[str, float | int | str]] = []
    if cfg.method == "loro":
        for episode, reward in enumerate(llm_returns, start=1):
            rows.append(
                {
                    "run": run_index,
                    "seed": seed,
                    "episode": episode,
                    "reward": reward,
                    "phase": "llm",
                }
            )

    if cfg.method == "llm-only":
        for episode in range(1, cfg.episodes + 1):
            rows.append(
                {
                    "run": run_index,
                    "seed": seed,
                    "episode": episode,
                    "reward": source_returns[(episode - 1) % len(source_returns)],
                    "phase": "llm",
                }
            )
        return pd.DataFrame(rows)
    if cfg.method == "random-only":
        _, random_returns = collect_random_episodes(
            cfg, seed, cfg.episodes
        )
        for episode, reward in enumerate(random_returns, start=1):
            rows.append(
                {
                    "run": run_index,
                    "seed": seed,
                    "episode": episode,
                    "reward": reward,
                    "phase": "random",
                }
            )
        return pd.DataFrame(rows)

    if cfg.method == "loro":
        if shared_algo is None:
            pretrain_set = select_first_episodes(
                source_dataset, cfg.pretrain_episodes
            )
            algo = pretrain_ddqn(pretrain_set, cfg, device)
        else:
            algo = shared_algo
        rewards = online_training(
            algo,
            cfg,
            seed,
            device,
            warm_start_episodes=cfg.pretrain_episodes,
            env=None if env_pair is None else env_pair[0],
            eval_env=None if env_pair is None else env_pair[1],
        )
    elif cfg.method == "on-policy":
        algo = double_dqn_config(
            cfg, cfg.online_target_update_interval
        ).create(device=device)
        rewards = online_training(algo, cfg, seed, device)
    elif cfg.method == "random-pretrain":
        random_dataset, random_returns = collect_random_episodes(
            cfg, seed, cfg.pretrain_episodes
        )
        for episode, reward in enumerate(random_returns, start=1):
            rows.append(
                {
                    "run": run_index,
                    "seed": seed,
                    "episode": episode,
                    "reward": reward,
                    "phase": "random-pretrain",
                }
            )
        algo = pretrain_ddqn(random_dataset, cfg, device)
        rewards = online_training(
            algo,
            cfg,
            seed,
            device,
            warm_start_episodes=cfg.pretrain_episodes,
        )
    elif cfg.method == "loro-mix":
        algo = double_dqn_config(
            cfg, cfg.online_target_update_interval
        ).create(device=device)
        offline_episodes = list(
            source_dataset.episodes[: cfg.pretrain_episodes]
        )
        rewards = online_training(
            algo, cfg, seed, device, offline_episodes=offline_episodes
        )
    else:
        raise ValueError(f"Unknown method: {cfg.method}")

    start_episode = len(rows) + 1
    for offset, reward in enumerate(rewards):
        rows.append(
            {
                "run": run_index,
                "seed": seed,
                "episode": start_episode + offset,
                "reward": reward,
                "phase": "online",
            }
        )
    assert len(rows) == cfg.episodes, (
        f"Expected {cfg.episodes} curve points, got {len(rows)}"
    )
    return pd.DataFrame(rows)


def summarize(curves: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    grouped = (
        curves.groupby(["method", "episode"], as_index=False)
        .agg(
            mean_reward=("reward", "mean"),
            std_reward=("reward", "std"),
            n_runs=("reward", "count"),
        )
        .sort_values(["method", "episode"])
    )
    grouped.to_csv(output_dir / "curve_summary.csv", index=False)

    final_rows = []
    for method, frame in curves.groupby("method"):
        final_rows.append(
            {
                "method": method,
                "n_runs": int(frame["run"].nunique()),
                "cumulative_reward_mean": float(frame.groupby("run")["reward"].sum().mean()),
                "final_10_episode_mean": float(frame.groupby("run").tail(10)["reward"].mean()),
            }
        )
    summary = pd.DataFrame(final_rows)
    summary.to_csv(output_dir / "run_summary.csv", index=False)
    return summary


def plot_curves(curves: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8.4, 4.7))
    for method, frame in curves.groupby("method"):
        pivot = frame.pivot_table(
            index="episode", columns="run", values="reward", aggfunc="first"
        )
        mean = pivot.mean(axis=1)
        std = pivot.std(axis=1).fillna(0.0)
        smooth_mean = mean.rolling(5, min_periods=1).mean()
        smooth_std = std.rolling(5, min_periods=1).mean()
        axis.plot(smooth_mean.index, smooth_mean.values, label=method)
        axis.fill_between(
            smooth_mean.index,
            smooth_mean.values - smooth_std.values,
            smooth_mean.values + smooth_std.values,
            alpha=0.16,
        )
    axis.set_xlabel("Episode")
    axis.set_ylabel("Episode reward (5-episode moving average)")
    axis.set_ylim(bottom=-205)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mountaincar_curves.png", dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce MountainCar LORO/DDQN experiments."
    )
    parser.add_argument(
        "--method",
        default="loro",
        choices=[
            "loro",
            "on-policy",
            "llm-only",
            "random-only",
            "random-pretrain",
            "loro-mix",
        ],
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--pretrain-episodes", type=int, default=10)
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--pretrain-steps-per-epoch", type=int, default=200)
    parser.add_argument("--max-episode-len", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--evaluation-trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--independent-seeds",
        action="store_true",
        help=(
            "Train LORO independently for every run. By default, the same "
            "mutating pretrained DDQN object is reused across runs, matching "
            "the authors' online_main.py."
        ),
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "gpu"], default="auto"
    )
    parser.add_argument("--data-path", default=OFFICIAL_DATA)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 2 episodes and 4 pretrain steps to verify the environment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_values = vars(args).copy()
    config_values.pop("smoke")
    cfg = ExperimentConfig(**config_values)
    if args.smoke:
        cfg.episodes = cfg.pretrain_episodes + 2
        cfg.pretrain_steps = 4
        cfg.pretrain_steps_per_epoch = 2
        cfg.runs = 1
        cfg.device = "cpu"

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.method == "loro" and not cfg.independent_seeds:
        import d3rlpy

        source_dataset = load_mdp_dataset(cfg.data_path)
        seed_everything(cfg.seed)
        pretrain_set = select_first_episodes(
            source_dataset, cfg.pretrain_episodes
        )
        shared_algo = pretrain_ddqn(
            pretrain_set, cfg, resolve_device(cfg.device)
        )
        env = gym.make(cfg.env_id)
        eval_env = gym.make(cfg.env_id)
        d3rlpy.envs.seed_env(env, cfg.seed)
        d3rlpy.envs.seed_env(eval_env, cfg.seed + 1)
        try:
            run_frames = [
                run_once(
                    cfg,
                    run_index,
                    shared_algo=shared_algo,
                    source_dataset=source_dataset,
                    env_pair=(env, eval_env),
                )
                for run_index in range(cfg.runs)
            ]
        finally:
            env.close()
            eval_env.close()
    else:
        run_frames = [
            run_once(cfg, run_index) for run_index in range(cfg.runs)
        ]
    curves = pd.concat(run_frames, ignore_index=True)
    curves["method"] = cfg.method
    curves["episode"] = curves["episode"].astype(int)
    curves.to_csv(output_dir / "curve_points.csv", index=False)
    summary = summarize(curves, output_dir)
    plot_curves(curves, output_dir)

    metadata = {
        "config": asdict(cfg),
        "paper_reference": {
            "algorithm": "LORO",
            "llm": "Qwen/Qwen2.5-7B-Instruct",
            "rl": "Double DQN (d3rlpy)",
        },
        "summary": summary.to_dict(orient="records"),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
    print(summary.to_string(index=False))
    print(f"Results written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
