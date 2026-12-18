"""Reproduce the MountainCar LORO experiment from the paper's released code."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from dataset_utils import (
    TransitionCorpus,
    build_transition_dataset,
    episode_returns,
    load_mdp_dataset,
    select_first_episodes,
)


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
    protocol: str = "author"
    device: str = "auto"
    data_path: str = OFFICIAL_DATA
    pretrained_model: str | None = None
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


def load_pretrained_ddqn(
    path: str | Path, device: str, cfg: ExperimentConfig | None = None
) -> Any:
    """Load an explicitly supplied DoubleDQN checkpoint."""
    import d3rlpy

    model_path = Path(path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Pretrained model not found: {model_path}")
    if model_path.suffix.lower() != ".d3":
        raise ValueError("External pretrained models must use d3rlpy .d3 format")
    if device.startswith("cuda"):
        # d3rlpy 2.6.1 passes "cuda:0" as a device index to torch's
        # map_location callback. Deserialize on CPU and then move every
        # trainable state explicitly.
        import torch

        algo = d3rlpy.load_learnable(str(model_path), device="cpu")
        algo.impl.modules.q_funcs.to(device)
        algo.impl.modules.targ_q_funcs.to(device)
        for state in algo.impl.modules.optim.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        algo._device = device
        algo.impl._device = device
    else:
        algo = d3rlpy.load_learnable(str(model_path), device=device)
    if not isinstance(algo, d3rlpy.algos.DoubleDQN):
        raise TypeError(
            f"Expected DoubleDQN checkpoint, got {type(algo).__name__}"
        )
    if cfg is not None:
        validate_pretrained_source(model_path, cfg)
        actual = algo.config
        checks = {
            "batch_size": (actual.batch_size, cfg.batch_size),
            "gamma": (actual.gamma, cfg.gamma),
            "learning_rate": (actual.learning_rate, cfg.learning_rate),
            "target_update_interval": (
                actual.target_update_interval,
                cfg.pretrain_target_update_interval,
            ),
        }
        mismatches = {
            name: values for name, values in checks.items()
            if values[0] != values[1]
        }
        if mismatches:
            raise ValueError(
                "External model hyperparameters differ from config: "
                f"{mismatches}"
            )
    return algo


def validate_pretrained_source(
    path: str | Path, cfg: ExperimentConfig
) -> dict[str, Any]:
    """Validate provenance stored next to an external pretraining checkpoint."""
    model_path = Path(path).resolve()
    metadata_path = model_path.parent / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Pretrained model metadata is required: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_config = metadata["config"]
    checks = {
        "seed": (source_config["seed"], cfg.seed),
        "pretrain_episodes": (
            source_config["pretrain_episodes"],
            cfg.pretrain_episodes,
        ),
        "pretrain_steps": (
            source_config["pretrain_steps"],
            cfg.pretrain_steps,
        ),
        "model_sha256": (
            metadata["model_sha256"],
            hashlib.sha256(model_path.read_bytes()).hexdigest(),
        ),
        "data_sha256": (
            metadata["data_sha256"],
            hashlib.sha256(Path(cfg.data_path).read_bytes()).hexdigest(),
        ),
    }
    mismatches = {
        name: values for name, values in checks.items()
        if values[0] != values[1]
    }
    if mismatches:
        raise ValueError(
            f"Pretrained model provenance differs from config: {mismatches}"
        )
    return {
        "path": str(model_path),
        "metadata_path": str(metadata_path),
        "sha256": checks["model_sha256"][1],
        "data_sha256": checks["data_sha256"][1],
        "pretrain_seed": source_config["seed"],
        "pretrain_episodes": source_config["pretrain_episodes"],
        "pretrain_steps": source_config["pretrain_steps"],
        "pretrain_device": metadata.get("device"),
    }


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


def evaluate_online(algo: Any, env: gym.Env, eval_env: gym.Env,
                    cfg: ExperimentConfig) -> float:
    if cfg.protocol == "author":
        from d3rlpy.metrics import EnvironmentEvaluator

        # Also preserve the evaluator's NumPy RNG draws at epsilon=0.
        return float(EnvironmentEvaluator(env, n_trials=cfg.evaluation_trials)(
            algo, dataset=None))
    return float(np.mean([
        evaluate_policy(algo, eval_env, cfg.max_episode_len)
        for _ in range(cfg.evaluation_trials)
    ]))


def make_env_pair(cfg: ExperimentConfig, seed: int) -> tuple[gym.Env, gym.Env]:
    import d3rlpy

    env, eval_env = gym.make(cfg.env_id), gym.make(cfg.env_id)
    d3rlpy.envs.seed_env(env, seed)
    d3rlpy.envs.seed_env(eval_env, seed if cfg.protocol == "author" else seed + 1)
    return env, eval_env


def collect_random_transition_corpus(
    cfg: ExperimentConfig, seed: int, n_episodes: int
) -> tuple[TransitionCorpus, list[float]]:
    """Collect one random action corpus with both observation sequences."""
    env = gym.make(cfg.env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    observations: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminals: list[int] = []
    random_returns: list[float] = []
    for _ in range(n_episodes):
        observation, _ = env.reset()
        episode_return = 0.0
        for step in range(cfg.max_episode_len):
            action = int(env.action_space.sample())
            next_observation, reward, terminated, truncated, _ = env.step(action)
            observations.append(
                np.asarray(observation, dtype=np.float32)
            )
            next_observations.append(
                np.asarray(next_observation, dtype=np.float32)
            )
            actions.append(action)
            rewards.append(float(reward))
            terminals.append(
                int(
                    terminated
                    or truncated
                    or step + 1 >= cfg.max_episode_len
                )
            )
            episode_return += float(reward)
            if terminated or truncated or step + 1 >= cfg.max_episode_len:
                break
            observation = next_observation
        random_returns.append(episode_return)
    env.close()

    return (
        TransitionCorpus(
            observations=np.asarray(observations, dtype=np.float32),
            next_observations=np.asarray(
                next_observations, dtype=np.float32
            ),
            actions=np.asarray(actions),
            rewards=np.asarray(rewards, dtype=np.float32),
            terminals=np.asarray(terminals, dtype=np.float32),
        ),
        random_returns,
    )


def collect_random_episodes(
    cfg: ExperimentConfig,
    seed: int,
    n_episodes: int,
    transition_format: str = "author_shift",
) -> tuple[Any, list[float]]:
    """Collect the random-pretrain control used in the paper's ablation."""
    corpus, random_returns = collect_random_transition_corpus(
        cfg, seed, n_episodes
    )
    return (
        build_transition_dataset(corpus, transition_format),
        random_returns,
    )


def collect_on_policy_episodes(
    cfg: ExperimentConfig, seed: int
) -> tuple[Any, list[float]]:
    """Collect the on-policy pretraining control used by Figure 4."""
    import d3rlpy

    seed_everything(seed)
    device = resolve_device(cfg.device)
    env = gym.make(cfg.env_id)
    d3rlpy.envs.seed_env(env, seed)
    algo = double_dqn_config(
        cfg, cfg.online_target_update_interval
    ).create(device=device)
    buffer = d3rlpy.dataset.ReplayBuffer(
        buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size),
        env=env,
    )
    explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
    returns = []
    try:
        for _ in range(cfg.pretrain_episodes):
            algo.fit_online(
                env=env,
                buffer=buffer,
                explorer=explorer,
                n_steps=cfg.max_episode_len,
                show_progress=False,
            )
            returns.append(float(buffer.episodes[-1].rewards.sum()))
        episodes = list(buffer.episodes)
        actions = np.concatenate(
            [np.asarray(episode.actions) for episode in episodes]
        )
        rewards = np.concatenate(
            [np.asarray(episode.rewards) for episode in episodes]
        )
        # LLM and random data both store the post-step observation. Replay the
        # collected actions to apply the same convention to on-policy data.
        replay_env = gym.make(cfg.env_id)
        observations = []
        try:
            replay_env.reset(seed=seed)
            for episode in episodes:
                replay_env.reset()
                for action in np.asarray(episode.actions).reshape(-1):
                    observation, _, terminated, truncated, _ = replay_env.step(
                        int(action)
                    )
                    observations.append(
                        np.asarray(observation, dtype=np.float32)
                    )
                    if terminated or truncated:
                        break
        finally:
            replay_env.close()
        observations = np.asarray(observations)
        terminals = np.zeros(len(rewards), dtype=np.int64)
        offset = 0
        for episode in episodes:
            offset += len(episode.actions)
            terminals[offset - 1] = 1
        dataset = d3rlpy.dataset.MDPDataset(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminals=terminals,
        )
    finally:
        env.close()
    if len(dataset.episodes) != cfg.pretrain_episodes:
        raise ValueError("On-policy data collection produced an unexpected episode count")
    return dataset, returns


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
        env, eval_env = make_env_pair(cfg, seed)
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
        rewards.append(evaluate_online(algo, env, eval_env, cfg))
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
    seed = cfg.seed if shared_algo is not None else cfg.seed + run_index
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
            if cfg.pretrained_model:
                algo = load_pretrained_ddqn(cfg.pretrained_model, device, cfg)
                seed_everything(seed)
            else:
                pretrain_set = select_first_episodes(
                    source_dataset, cfg.pretrain_episodes
                )
                algo = pretrain_ddqn(pretrain_set, cfg, device)
                if cfg.protocol == "author":
                    # The published pretraining and online scripts seed separately.
                    seed_everything(seed)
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
        if cfg.protocol == "author":
            seed_everything(seed)
        rewards = online_training(
            algo,
            cfg,
            seed,
            device,
            warm_start_episodes=cfg.pretrain_episodes,
        )
    elif cfg.method == "on-policy-pretrain":
        on_policy_dataset, on_policy_returns = collect_on_policy_episodes(
            cfg, seed
        )
        for episode, reward in enumerate(on_policy_returns, start=1):
            rows.append(
                {
                    "run": run_index,
                    "seed": seed,
                    "episode": episode,
                    "reward": reward,
                    "phase": "on-policy-pretrain",
                }
            )
        algo = pretrain_ddqn(on_policy_dataset, cfg, device)
        if cfg.protocol == "author":
            seed_everything(seed)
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

    model_dir = Path(cfg.output_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_tmp = model_dir / f"round_{run_index + 1:02d}.tmp.d3"
    algo.save(str(model_tmp))
    model_tmp.replace(model_dir / f"round_{run_index + 1:02d}.d3")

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
            "on-policy-pretrain",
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
    parser.add_argument("--protocol", choices=["author", "legacy"], default="author",
                        help="author: evaluate on training env with d3rlpy; legacy: old separate evaluator")
    parser.add_argument("--resume", action="store_true",
                        help="Resume last completed round using the same arguments and output directory")
    parser.add_argument("--stop-after-runs", type=int,
                        help="Stop cleanly after this many total completed rounds (resume later)")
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
        "--device",
        choices=["cuda", "gpu"],
        default="cuda",
        help="Formal experiments are GPU-only (resolved to cuda:0)",
    )
    parser.add_argument("--data-path", default=OFFICIAL_DATA)
    parser.add_argument(
        "--pretrained-model",
        type=Path,
        help="Load this DoubleDQN .d3 checkpoint instead of pretraining LORO",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 2 episodes and 4 pretrain steps to verify the environment.",
    )
    return parser.parse_args()


def run_experiment(cfg: ExperimentConfig, resume: bool = False,
                   stop_after_runs: int | None = None) -> pd.DataFrame:
    from experiment_state import (atomic_csv, atomic_json, fingerprint,
                                  load_checkpoint, save_checkpoint)

    if cfg.protocol not in {"author", "legacy"}:
        raise ValueError("Invalid protocol")
    if cfg.pretrained_model:
        cfg.pretrained_model = str(Path(cfg.pretrained_model).resolve())
        if cfg.method != "loro":
            raise ValueError("External pretrained models are only supported for method=loro")
        if cfg.protocol != "author":
            raise ValueError(
                "External pretrained models require protocol=author because "
                "the legacy protocol needs the original pretraining RNG state"
            )
        model_path = Path(cfg.pretrained_model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Pretrained model not found: {model_path}")
        if model_path.suffix.lower() != ".d3":
            raise ValueError("External pretrained models must use .d3 format")
    for name in ("runs", "episodes", "pretrain_steps", "pretrain_steps_per_epoch",
                 "max_episode_len", "evaluation_trials", "batch_size", "buffer_size"):
        if getattr(cfg, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if cfg.pretrain_episodes <= 0 or (cfg.method in {
            "loro", "random-pretrain", "on-policy-pretrain"}
                                    and cfg.episodes <= cfg.pretrain_episodes):
        raise ValueError("Need positive pretrain episodes and at least one online block")
    if stop_after_runs is not None and not 1 <= stop_after_runs <= cfg.runs:
        raise ValueError("stop-after-runs must be between 1 and runs")
    output_dir = Path(cfg.output_dir)
    checkpoint = output_dir / "checkpoint.pkl"
    if not resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory is nonempty; use a new directory or --resume")
    inputs = fingerprint(cfg)
    if cfg.pretrained_model:
        inputs["external_pretrained_model"] = validate_pretrained_source(
            cfg.pretrained_model, cfg
        )
    config = asdict(cfg)
    # Record the actual backend, even when the command used --device auto.
    inputs["resolved_device"] = resolve_device(cfg.device)
    frames, shared_algo, env_pair = [], None, None
    source_dataset = None
    if cfg.method in {"loro", "loro-mix", "llm-only"}:
        source_dataset = load_mdp_dataset(cfg.data_path)
        if len(source_dataset.episodes) < cfg.pretrain_episodes:
            raise ValueError("Dataset contains too few pretraining episodes")
    if resume:
        state = load_checkpoint(checkpoint, config, inputs)
        frames = state["frames"]
        shared_algo, env_pair = state["shared_algo"], state["env_pair"]
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        if cfg.method == "loro" and not cfg.independent_seeds:
            seed_everything(cfg.seed)
            if cfg.pretrained_model:
                shared_algo = load_pretrained_ddqn(
                    cfg.pretrained_model, resolve_device(cfg.device), cfg
                )
            else:
                shared_algo = pretrain_ddqn(
                    select_first_episodes(source_dataset, cfg.pretrain_episodes),
                    cfg, resolve_device(cfg.device))
            if cfg.pretrained_model:
                model_dir = output_dir / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                initial_tmp = model_dir / "initial.tmp.d3"
                shared_algo.save(str(initial_tmp))
                initial_tmp.replace(model_dir / "initial.d3")
                atomic_json(
                    output_dir / "pretrained_source.json",
                    inputs["external_pretrained_model"],
                )
            if cfg.protocol == "author":
                seed_everything(cfg.seed)
            env_pair = make_env_pair(cfg, cfg.seed)
        save_checkpoint(checkpoint, dict(config=config, fingerprint=inputs, frames=frames,
                                        shared_algo=shared_algo, env_pair=env_pair))

    def persist_results():
        # Rebuild CSV views if a crash occurred after committing the checkpoint.
        for index, frame in enumerate(frames, start=1):
            atomic_csv(output_dir / f"round_{index:02d}.csv", frame)
        curves = pd.concat(frames, ignore_index=True)
        atomic_csv(output_dir / "curve_points.csv", curves)
        summary = summarize(curves, output_dir)
        atomic_json(output_dir / "metadata.json", {
            "config": config, "fingerprint": inputs,
            "completed_runs": len(frames),
            "status": "complete" if len(frames) == cfg.runs else "partial",
            "evaluation_protocol": cfg.protocol,
            "model_initialization": (
                "external_pretrained" if cfg.pretrained_model
                else "trained_in_run"
            ),
            "seed_semantics": "initial seed, no reseeding across shared LORO rounds"
                if shared_algo is not None else "seed + run index; independent models",
            "summary": summary.to_dict(orient="records"),
        })
        return curves

    try:
        target_runs = stop_after_runs if stop_after_runs is not None else cfg.runs
        for run_index in range(len(frames), target_runs):
            print(f"Starting round {run_index + 1}/{cfg.runs}", flush=True)
            frame = run_once(cfg, run_index, shared_algo=shared_algo,
                             source_dataset=source_dataset, env_pair=env_pair)
            frame["method"] = cfg.method
            frames.append(frame)
            # This is the authoritative commit point; an interrupted round is replayed.
            save_checkpoint(checkpoint, dict(config=config, fingerprint=inputs, frames=frames,
                                            shared_algo=shared_algo, env_pair=env_pair))
            persist_results()
            print(f"Completed round {run_index + 1}: return={frame.reward.sum():.1f}", flush=True)
        curves = persist_results()
        plot_curves(curves, output_dir)
        return curves
    finally:
        if env_pair is not None:
            for env in env_pair:
                env.close()


def main() -> None:
    args = parse_args()
    config_values = vars(args).copy()
    config_values.pop("smoke")
    resume = config_values.pop("resume")
    stop_after_runs = config_values.pop("stop_after_runs")
    cfg = ExperimentConfig(**config_values)
    if args.smoke:
        cfg.episodes = cfg.pretrain_episodes + 2
        cfg.pretrain_steps = 4
        cfg.pretrain_steps_per_epoch = 2
        cfg.runs = 1
        cfg.device = "cuda"
    run_experiment(cfg, resume=resume, stop_after_runs=stop_after_runs)
    print(f"Results written to {Path(cfg.output_dir).resolve()}")


if __name__ == "__main__":
    main()
