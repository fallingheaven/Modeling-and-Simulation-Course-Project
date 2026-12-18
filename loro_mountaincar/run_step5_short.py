"""True five-window GPU experiments and matched resets after a short first window."""
import argparse
import json
from pathlib import Path

import d3rlpy
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from d3rlpy.logging import NoopAdapterFactory

from compare_step4_gpu import ROOT, SEED, check, sha
from dataset_utils import (build_transition_dataset, episode_returns, load_mdp_dataset,
                           select_first_episodes)
from experiment_state import atomic_csv, atomic_json, load_checkpoint, save_checkpoint
from run_step5_boundary import (ARMS, BASE, DEVICE, SEEDS, WIDTH, enforce_environment,
                                new_buffer, read, reload_offline, rng_signature, source)
from train import (OFFICIAL_DATA, ExperimentConfig, double_dqn_config, evaluate_online,
                   make_env_pair, seed_everything)

FRESH = ("online", "mix", "split", "retain")
OFFSET = 10000


def location(arm, seed, segment, mode="main"):
    return BASE / "short" / f"{arm}_{seed}" / f"r{segment}_{mode}"


def block(model, envs, buffer, cfg):
    env, evaluation = envs
    model.fit_online(env=env, buffer=buffer, n_steps=cfg.max_episode_len,
                     explorer=d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon),
                     logger_adapter=NoopAdapterFactory(), show_progress=False)
    return evaluate_online(model, env, evaluation, cfg)


def collect_capped(env, cfg):
    """Same env and action_space as online, respecting both Gymnasium flags."""
    states, actions, rewards, terminals, prefix = [], [], [], [], []
    for _ in range(cfg.pretrain_episodes):
        env.reset()
        score = 0.
        for t in range(1, cfg.max_episode_len + 1):
            action = int(env.action_space.sample())
            state, reward, done, truncated, _ = env.step(action)
            states.append(state.copy())
            actions.append(action)
            rewards.append(reward)
            stop = bool(done or truncated or t == cfg.max_episode_len)
            terminals.append(int(stop))
            score += reward
            if stop:
                break
        prefix.append(float(score))
    data = dict(observations=np.asarray(states), actions=np.asarray(actions),
                rewards=np.asarray(rewards), terminals=np.asarray(terminals))
    return data, prefix


def snapshot(path, model):
    tmp = path.with_suffix(".tmp.d3")
    model.save(str(tmp))
    tmp.replace(path)


def prepare(arm, seed, segment, mode):
    shared = arm in ARMS
    check(mode == "main" or (shared and mode == "reset" and segment == 2), "invalid branch")
    cfg = ExperimentConfig(seed=seed+OFFSET, device="cuda", pretrain_steps=3000)
    root = location(arm, seed, segment, mode)
    config = dict(arm=arm, seed=seed, online_seed=cfg.seed, segment=segment, mode=mode,
                  online_blocks=300 if arm == "online" else WIDTH,
                  target_update_interval=200 if shared else 1000)
    fp = dict(**enforce_environment(cfg), runner=sha(Path(__file__)),
              boundary_lib=sha(ROOT / "run_step5_boundary.py"),
              resolved_device=DEVICE, dataset_sha256=sha(ROOT / OFFICIAL_DATA))
    if shared:
        original, _, _ = source(arm, seed)
        init_path = original / "models/initial.d3"
        fp["initial_sha256"] = sha(init_path)
    if segment > 1:
        prev = location(arm, seed, segment-1)
        record = read(prev / "progress.json")
        prior = read(prev / "provenance.json")
        fp["parent_sha256"] = sha(prev / "checkpoint.pkl")
        check(record["status"] == "complete" and record["checkpoint_sha256"] == fp["parent_sha256"],
              "invalid previous segment")
        check(prior["fingerprint"]["runner"] == fp["runner"] and
              prior["config"] == dict(config, segment=segment-1, mode="main"), "parent mismatch")
    if (root / "checkpoint.pkl").exists():
        return root, load_checkpoint(root / "checkpoint.pkl", config, fp), cfg
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    (root / "models").mkdir(parents=True)
    if segment == 1:
        seed_everything(cfg.seed)
        envs = make_env_pair(cfg, cfg.seed)
        envs[0].action_space.seed(cfg.seed)
    else:
        parent = load_checkpoint(prev / "checkpoint.pkl", prior["config"], prior["fingerprint"])
        envs = parent["envs"]
    env = envs[0]
    start_rng = rng_signature(envs)
    if shared:
        if segment == 1:
            model = double_dqn_config(cfg, 200).create(device=DEVICE)
            model.build_with_env(env)
            reload_offline(model, init_path)
            seed_everything(cfg.seed)
        else:
            model = parent["model"]
            if mode == "reset":
                reload_offline(model, init_path)
        check(rng_signature(envs) == start_rng, "shared selection changed RNG")
    else:
        model = double_dqn_config(cfg, 1000).create(device=DEVICE)

    buffer = new_buffer(env, cfg)
    if shared:
        prefix = pd.read_csv(original / "curve_points.csv").reward.iloc[:10].tolist()
    elif arm == "mix":
        dataset = select_first_episodes(load_mdp_dataset(ROOT / OFFICIAL_DATA), 10)
        prefix = episode_returns(dataset)
        for episode in dataset.episodes:
            buffer.append_episode(episode)
    elif arm == "split":
        # Ten online training blocks, including their author-style evaluations.
        prefix = [block(model, envs, buffer, cfg) for _ in range(10)]
    elif arm == "retain":
        raw, prefix = collect_capped(env, cfg)
        np.savez_compressed(root / "random_data.npz", **raw)
        dataset = d3rlpy.dataset.MDPDataset(**raw)
        for episode in dataset.episodes:
            buffer.append_episode(episode)
    else:
        prefix = []
    before_fit = int(model.grad_step)
    if arm in {"split", "retain"}:
        model.fit(buffer, n_steps=3000, n_steps_per_epoch=200,
                  logger_adapter=NoopAdapterFactory(), show_progress=False)
        check(model.grad_step == before_fit + 3000, "offline training steps")
    if model.impl is None:
        model.build_with_env(env)
    check(model.impl.device == DEVICE and len(prefix) + config["online_blocks"] == 300, "layout")
    check(all(-200 <= x <= -1 for x in prefix), "invalid prefix")
    ready = rng_signature(envs)
    initial = root / "models/b0.d3"
    snapshot(initial, model)
    state = dict(config=config, fingerprint=fp, envs=envs, model=model, buffer=buffer,
                 initial_returns=prefix, rewards=[])
    atomic_json(root / "provenance.json", dict(
        config=config, fingerprint=fp, start_step=model.grad_step, before_fit_step=before_fit,
        initial_returns=prefix, buffer_count=buffer.transition_count, start_rng=start_rng,
        ready_rng=ready, start_model_sha256=sha(initial)))
    save_checkpoint(root / "checkpoint.pkl", state)
    return root, state, cfg


def publish(root, state, status):
    save_checkpoint(root / "checkpoint.pkl", state)
    prefix, values = state["initial_returns"], state["rewards"]
    cfg = state["config"]
    frame = pd.DataFrame(dict(point=np.arange(1, len(prefix)+len(values)+1),
                              phase=["prefix"]*len(prefix)+["online"]*len(values),
                              reward=prefix+values))
    atomic_csv(root / "curve.csv", frame)
    record = dict(**cfg, status=status, completed=len(values),
                  grad_step=state["model"].grad_step,
                  first_online=values[0] if values else None)
    if status == "complete":
        record.update(checkpoint_sha256=sha(root / "checkpoint.pkl"),
                      curve_sha256=sha(root / "curve.csv"), score=sum(prefix+values),
                      model_sha256=sha(root / f"models/b{len(values)}.d3"))
    atomic_json(root / "progress.json", record)


def run(arm, seed, segment, mode, stop=None):
    root, state, cfg = prepare(arm, seed, segment, mode)
    try:
        rewards = state["rewards"]
        total = state["config"]["online_blocks"]
        if len(rewards) == total:
            if read(root / "progress.json")["status"] != "complete":
                publish(root, state, "complete")
            return
        target = min(total, stop) if stop else total
        check(target > len(rewards), "stop is behind checkpoint")
        publish(root, state, "running")
        for i in range(len(rewards)+1, target+1):
            r = block(state["model"], state["envs"], state["buffer"], cfg)
            rewards.append(r)
            if i in (1, 10, 50, 100, 200, WIDTH, total):
                snapshot(root / f"models/b{i}.d3", state["model"])
            if i == target or i in (1, WIDTH) or i % 50 == 0:
                publish(root, state, "complete" if i == total else
                        "paused" if i == target else "running")
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=[*ARMS, *FRESH])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--segment", type=int, choices=range(1, 6))
    p.add_argument("--mode", choices=["main", "reset"], default="main")
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    if args.segment:
        run(args.arm, args.seed, args.segment, args.mode, args.stop)
    else:
        for k in range(1, 6):
            run(args.arm, args.seed, k, "main")
        if args.arm in ARMS:
            run(args.arm, args.seed, 2, "reset")
