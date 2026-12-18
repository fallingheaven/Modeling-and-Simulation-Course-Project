"""Observe actual training transitions in a replay of the historical first-round prefix."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import pandas as pd
from d3rlpy.metrics import EnvironmentEvaluator

import train
from experiment_state import atomic_csv


class TrainingTrace(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.collecting = True
        self.clear()

    def clear(self):
        self.goals = 0
        self.steps = 0
        self.actions = [0, 0, 0]
        self.peak = float("-inf")

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if self.collecting:
            self.actions[int(action)] += 1
            self.goals += int(terminated)
            self.steps += 1
            self.peak = max(self.peak, float(observation[0]))
        return observation, reward, terminated, truncated, info


def trace(protocol, blocks, eval_env_mode=None, evaluator_choice=None):
    root = Path(__file__).resolve().parent
    results = root / "results"
    label = protocol if eval_env_mode is None else f"{protocol}_{eval_env_mode}_mixed"
    if evaluator_choice and evaluator_choice != protocol:
        label = f"{protocol}_eval_{evaluator_choice}"
    work = root / ".runs" / "protocol_trace" / label
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    cfg = train.ExperimentConfig(protocol=protocol, pretrain_steps=3000, device="cpu",
                                 episodes=10 + blocks, data_path=str(root / train.OFFICIAL_DATA))
    dataset = train.load_mdp_dataset(cfg.data_path)
    train.seed_everything(cfg.seed)
    model = train.pretrain_ddqn(train.select_first_episodes(dataset, 10), cfg, "cpu")
    if protocol == "author":
        train.seed_everything(cfg.seed)
    # In mixed cells keep the environment seeds identical to the corresponding
    # environment choice, but reverse the evaluator's per-step NumPy draw.
    if eval_env_mode:
        cfg.protocol = "author" if eval_env_mode == "training" else "legacy"
    elif evaluator_choice:
        cfg.protocol = evaluator_choice
    env, eval_env = train.make_env_pair(cfg, cfg.seed)
    observed = TrainingTrace(env)
    evaluator = train.evaluate_online
    rows = []

    def record(algo, training_env, separate_env, config):
        observed.collecting = False
        try:
            if eval_env_mode == "training":
                score = train.evaluate_policy(algo, training_env, config.max_episode_len)
            elif eval_env_mode == "separate":
                score = float(EnvironmentEvaluator(separate_env, n_trials=1)(algo, dataset=None))
            else:
                score = evaluator(algo, training_env, separate_env, config)
        finally:
            observed.collecting = True
        assert observed.steps == cfg.max_episode_len
        rows.append(dict(block=len(rows) + 1, train_goals=observed.goals,
                         train_peak=observed.peak, train_left=observed.actions[0],
                         train_coast=observed.actions[1], train_right=observed.actions[2],
                         evaluation_reward=score))
        observed.clear()
        return score

    try:
        with patch.object(train, "evaluate_online", record):
            train.online_training(model, cfg, cfg.seed, "cpu", warm_start_episodes=10,
                                  env=observed, eval_env=eval_env)
    finally:
        observed.close()
        eval_env.close()
    frame = pd.DataFrame(rows)
    if eval_env_mode is None:
        if cfg.protocol == protocol:
            original = "author_protocol_3000_cpu" if protocol == "author" else "author_sequential_3000_cpu"
            folder = results / original
        else:
            stage = "reset" if protocol == "author" else "continue"
            folder = results / "protocol_ablation" / f"{stage}_{cfg.protocol}_42069"
        reference = pd.read_csv(folder / "curve_points.csv")
        expected = reference.query("run == 0 and phase == 'online'").reward.iloc[:blocks]
        assert frame.evaluation_reward.tolist() == expected.tolist()
    atomic_csv(results / "protocol_ablation" / f"training_trace_{label}.csv", frame)
    print(frame[["train_goals", "train_left", "train_coast", "train_right"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["author", "legacy"])
    parser.add_argument("--blocks", type=int, default=290, choices=range(1, 291))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mixed-eval-env", choices=["separate", "training"],
                       help="Separate env with d3rlpy draws or training env without draws.")
    group.add_argument("--evaluator", choices=["legacy", "author"],
                       help="Choose the intact evaluation protocol independently of online reseeding.")
    args = parser.parse_args()
    trace(args.protocol, args.blocks, args.mixed_eval_env, args.evaluator)
