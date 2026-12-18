"""Run a resumable GPU-only 5990-block ablation condition."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import d3rlpy
import gymnasium as gym
import numpy as np
import pandas as pd
from d3rlpy.logging import NoopAdapterFactory

from dataset_utils import (
    TransitionCorpus,
    build_transition_dataset,
    load_mdp_dataset,
    select_first_episodes,
    transition_corpus_sha256,
    transition_corpus_from_author_dataset,
)
from experiment_state import (atomic_csv, atomic_json, fingerprint,
                              load_checkpoint, save_checkpoint)
from train import (OFFICIAL_DATA, ExperimentConfig, collect_on_policy_episodes,
                   collect_random_episodes, collect_random_transition_corpus,
                   double_dqn_config, episode_returns, evaluate_online,
                   load_pretrained_ddqn, make_env_pair, pretrain_ddqn,
                   resolve_device, seed_everything, validate_pretrained_source)


ROOT = Path(__file__).resolve().parent
BLOCKS = 5990
METHODS = {
    "loro", "random-pretrain", "on-policy-pretrain",
    "on-policy", "loro-mix",
    "llm-standard", "llm-author-shift",
    "random-standard", "random-author-shift",
    "on-policy-author-shift",
}
TRANSITION_METHODS = {
    "llm-standard": ("llm", "standard"),
    "llm-author-shift": ("llm", "author_shift"),
    "random-standard": ("random", "standard"),
    "random-author-shift": ("random", "author_shift"),
    "on-policy-author-shift": ("on-policy", "author_shift"),
}
PRETRAIN_METHODS = {
    "loro", "random-pretrain", "on-policy-pretrain",
    *TRANSITION_METHODS,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument(
        "--llm-data-seed",
        type=int,
        default=42069,
        help="Environment seed used to reconstruct the released LLM trajectories",
    )
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--stop-after-blocks", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrained-model", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def save_final_outputs(out, config, inputs, rewards, initial_returns, model,
                       blocks):
    online = pd.DataFrame(
        {
            "run": 0,
            "seed": config["seed"],
            "episode": np.arange(1, len(rewards) + 1),
            "reward": rewards,
            "phase": "online",
            "method": config["method"],
        }
    )
    prefix = None
    if config["method"] == "loro" or config["method"].startswith("llm-"):
        prefix = "llm"
    elif (
        config["method"] == "random-pretrain"
        or config["method"].startswith("random-")
    ):
        prefix = "random-pretrain"
    elif config["method"] in {"on-policy-pretrain", "on-policy-author-shift"}:
        prefix = "on-policy-pretrain"
    if prefix is not None:
        initial = pd.DataFrame(
            {
                "run": 0,
                "seed": config["seed"],
                "episode": np.arange(1, len(initial_returns) + 1),
                "reward": initial_returns,
                "phase": prefix,
                "method": config["method"],
            }
        )
        curves = pd.concat([initial, online], ignore_index=True)
    else:
        curves = online
    atomic_csv(out / "online_scores.csv", online)
    atomic_csv(out / "curve_points.csv", curves)
    model_path = out / "models/round_01.d3"
    model.save(str(model_path))
    atomic_json(
        out / "metadata.json",
        {
            "config": config,
            "fingerprint": inputs,
            "status": "complete" if len(rewards) == blocks else "paused",
            "completed_runs": 1,
            "resolved_device": inputs["resolved_device"],
            "online_blocks": len(rewards),
            "online_cumulative_return": float(np.sum(rewards)),
            "last_100_mean": float(np.mean(rewards[-100:])),
            "last_500_mean": float(np.mean(rewards[-500:])),
            "model_path": str(model_path),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
    )
    return curves


class PolicyRecorder(gym.Wrapper):
    """Keep the actual post-step states, including the last state before reset."""

    def __init__(self, env):
        super().__init__(env)
        self.rows = []

    def reset(self, **kwargs):
        self.current, info = self.env.reset(**kwargs)
        return self.current, info

    def step(self, action):
        result = self.env.step(action)
        obs, reward, done, truncated, _ = result
        self.rows.append((self.current.copy(), obs.copy(), int(action),
                          reward, done or truncated))
        self.current = obs
        return result


def collect_policy_corpus(cfg):
    # fit_online resets both on entry and after a terminal/truncated step.
    # Replaying actions with just one reset per episode changes the trajectory.
    seed_everything(cfg.seed)
    env = PolicyRecorder(gym.make(cfg.env_id))
    try:
        d3rlpy.envs.seed_env(env, cfg.seed)
        collector = double_dqn_config(
            cfg, cfg.online_target_update_interval
        ).create(device="cuda:0")
        buffer = d3rlpy.dataset.ReplayBuffer(
            buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size), env=env
        )
        explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
        for _ in range(cfg.pretrain_episodes):
            collector.fit_online(
                env=env, buffer=buffer, explorer=explorer,
                n_steps=cfg.max_episode_len, show_progress=False,
                logger_adapter=NoopAdapterFactory(),
            )
        corpus = TransitionCorpus(*(np.asarray(col) for col in zip(*env.rows)))
        episodes = buffer.episodes
        if (len(episodes) != cfg.pretrain_episodes or
                corpus.episode_lengths != [len(e.actions) for e in episodes]):
            raise ValueError("Unexpected on-policy collection boundaries")
        for name in ("observations", "actions", "rewards"):
            actual = np.concatenate([getattr(e, name) for e in episodes])
            expected = getattr(corpus, name)
            np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
        return corpus
    finally:
        env.close()


def prepare_transition_data(cfg, method, llm_data_seed, resume=False):
    family, transition_format = TRANSITION_METHODS[method]
    if family == "llm":
        source = load_mdp_dataset(cfg.data_path)
        selected = select_first_episodes(source, cfg.pretrain_episodes)
        corpus = transition_corpus_from_author_dataset(
            selected, llm_data_seed
        )
        initial_returns = episode_returns(selected)
    elif family == "on-policy":
        path = Path(cfg.output_dir) / "policy_corpus.npz"
        if resume:
            with np.load(path, allow_pickle=False) as saved:
                corpus = TransitionCorpus(**saved)
        else:
            corpus = collect_policy_corpus(cfg)
        initial_returns = np.add.reduceat(
            corpus.rewards, np.cumsum([0] + corpus.episode_lengths[:-1])
        ).tolist()
    else:
        corpus, initial_returns = collect_random_transition_corpus(
            cfg, cfg.seed, cfg.pretrain_episodes
        )
    return (
        build_transition_dataset(corpus, transition_format),
        initial_returns,
        corpus,
    )


def main():
    args = parse_args()
    if args.blocks <= 0:
        raise ValueError("blocks must be positive")
    target = (
        args.stop_after_blocks
        if args.stop_after_blocks is not None else args.blocks
    )
    if not 1 <= target <= args.blocks:
        raise ValueError("stop-after-blocks must be between 1 and blocks")
    out = args.output_dir.resolve()
    checkpoint = out / "checkpoint.pkl"
    cfg = ExperimentConfig(
        method=args.method,
        episodes=args.blocks + cfg_extra(),
        pretrain_steps=3000,
        seed=args.seed,
        device="cuda",
        data_path=str(ROOT / OFFICIAL_DATA),
        output_dir=str(out),
        pretrained_model=(
            str(args.pretrained_model.resolve())
            if args.pretrained_model else None
        ),
    )
    config, inputs = asdict(cfg), fingerprint(cfg)
    inputs["resolved_device"] = resolve_device(cfg.device)
    inputs["runner"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if cfg.pretrained_model:
        inputs["external_pretrained_model"] = validate_pretrained_source(
            cfg.pretrained_model, cfg
        )
    if inputs["resolved_device"] != "cuda:0":
        raise RuntimeError("Formal ablation must run on CUDA")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    transition_data = None
    if cfg.method in TRANSITION_METHODS:
        _, transition_format = TRANSITION_METHODS[cfg.method]
        transition_data = prepare_transition_data(
            cfg, cfg.method, args.llm_data_seed, args.resume
        )
        corpus = transition_data[2]
        inputs["transition_format"] = transition_format
        inputs["transition_semantics"] = {
            "standard": "(s_t, a_t, r_t, s_(t+1))",
            "author_shift": "post-step observation array order",
        }[transition_format]
        inputs["transition_episode_lengths"] = corpus.episode_lengths
        inputs["transition_corpus_sha256"] = transition_corpus_sha256(corpus)
        if cfg.method == "on-policy-author-shift":
            inputs["collection"] = "cuda:0 fit_online, recorded env.step"
        else:
            inputs["llm_data_seed"] = args.llm_data_seed
        inputs["pretrain_seed_reset_after_data_construction"] = True

    work = ROOT / ".runs" / "gpu_resumable" / out.name
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    if args.resume:
        state = load_checkpoint(checkpoint, config, inputs)
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Nonempty output directory: {out}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "models").mkdir()
        seed_everything(cfg.seed)
        initial_returns = []
        offline_episodes = None
        if cfg.method == "loro":
            if not cfg.pretrained_model:
                raise ValueError("method=loro requires --pretrained-model")
            model = load_pretrained_ddqn(
                cfg.pretrained_model, "cuda:0", cfg
            )
            dataset = load_mdp_dataset(cfg.data_path)
            initial_returns = episode_returns(dataset)[:cfg.pretrain_episodes]
        elif cfg.method == "random-pretrain":
            dataset, initial_returns = collect_random_episodes(
                cfg, cfg.seed, cfg.pretrain_episodes
            )
            model = pretrain_ddqn(dataset, cfg, "cuda:0")
        elif cfg.method == "on-policy-pretrain":
            dataset, initial_returns = collect_on_policy_episodes(
                cfg, cfg.seed
            )
            model = pretrain_ddqn(dataset, cfg, "cuda:0")
        elif cfg.method in TRANSITION_METHODS:
            dataset, initial_returns, corpus = transition_data
            if cfg.method == "on-policy-author-shift":
                np.savez_compressed(out / "policy_corpus.npz", **vars(corpus))
                atomic_json(out / "collection.json", inputs)
            # d3rlpy dataset construction consumes global RNG. Reset after
            # construction so all controlled branches enter DDQN pretraining
            # from the same initialization and sampling stream.
            seed_everything(cfg.seed)
            model = pretrain_ddqn(dataset, cfg, "cuda:0")
        else:
            model = double_dqn_config(
                cfg, cfg.online_target_update_interval
            ).create(device="cuda:0")
            if cfg.method == "loro-mix":
                dataset = load_mdp_dataset(cfg.data_path)
                offline_episodes = list(
                    dataset.episodes[:cfg.pretrain_episodes]
                )

        if cfg.method in PRETRAIN_METHODS:
            seed_everything(cfg.seed)
        env, eval_env = make_env_pair(cfg, cfg.seed)
        if cfg.method not in PRETRAIN_METHODS:
            model.build_with_env(env)
        model.save(str(out / "models/initial.d3"))
        buffer = d3rlpy.dataset.ReplayBuffer(
            buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size),
            env=env,
        )
        if offline_episodes:
            for episode in offline_episodes:
                buffer.append_episode(episode)
        state = {
            "config": config,
            "fingerprint": inputs,
            "model": model,
            "envs": (env, eval_env),
            "buffer": buffer,
            "rewards": [],
            "initial_returns": initial_returns,
        }
        if cfg.pretrained_model:
            atomic_json(
                out / "pretrained_source.json",
                inputs["external_pretrained_model"],
            )
        save_checkpoint(checkpoint, state)

    model = state["model"]
    env, eval_env = state["envs"]
    buffer, rewards = state["buffer"], state["rewards"]
    explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
    logger = NoopAdapterFactory()

    def report(status):
        atomic_json(
            out / "progress.json",
            {
                "status": status,
                "method": cfg.method,
                "seed": cfg.seed,
                "completed_blocks": len(rewards),
                "target_blocks": target,
                "total_blocks": args.blocks,
                "resolved_device": inputs["resolved_device"],
            },
        )

    try:
        report("running")
        for block in range(len(rewards), target):
            model.fit_online(
                env=env,
                buffer=buffer,
                explorer=explorer,
                n_steps=cfg.max_episode_len,
                logger_adapter=logger,
                show_progress=False,
            )
            rewards.append(evaluate_online(model, env, eval_env, cfg))
            if (block + 1) % 50 == 0 or block + 1 == target:
                save_checkpoint(checkpoint, state)
                atomic_csv(
                    out / "online_scores.csv",
                    pd.DataFrame(
                        {
                            "run": 0,
                            "seed": cfg.seed,
                            "episode": np.arange(1, len(rewards) + 1),
                            "reward": rewards,
                            "phase": "online",
                            "method": cfg.method,
                        }
                    ),
                )
                report("running")
        curves = save_final_outputs(
            out, config, inputs, rewards, state["initial_returns"], model,
            args.blocks,
        )
        report("complete" if len(rewards) == args.blocks else "paused")
        print(
            f"Complete {cfg.method} seed={cfg.seed}: "
            f"return={curves[curves.phase == 'online'].reward.sum():.1f}"
        )
    finally:
        env.close()
        eval_env.close()


def cfg_extra():
    # Only used to make ExperimentConfig.episodes plausible for provenance.
    return 10


if __name__ == "__main__":
    main()
