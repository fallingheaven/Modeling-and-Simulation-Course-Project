"""Continue the seed-before-dataset arm from its archived round-one state."""
import hashlib
import json
import sys
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd
import torch
from d3rlpy.logging import NoopAdapterFactory

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(ROOT))
from experiment_state import atomic_csv, atomic_json, fingerprint, load_checkpoint, save_checkpoint
from train import ExperimentConfig, evaluate_online, resolve_device, validate_pretrained_source

SOURCE = EXPERIMENT / "online_before"
OUT = EXPERIMENT / "online_before_continued"
BLOCKS = 5990
TARGET = 5 * BLOCKS
FLOOR = 1000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore():
    meta = read(SOURCE / "metadata.json")
    cfg = ExperimentConfig(**meta["config"])
    fp = fingerprint(cfg)
    fp.update(resolved_device=resolve_device(cfg.device), runner=sha(ROOT / "run_gpu_ablation.py"),
              external_pretrained_model=validate_pretrained_source(Path(cfg.pretrained_model), cfg))
    assert fp == meta["fingerprint"] and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090"
    assert meta["online_blocks"] == BLOCKS and cfg.seed == 42069 and cfg.runs == 5
    assert Path(cfg.pretrained_model) == EXPERIMENT / "before/model.d3"
    parent = SOURCE / "checkpoint.pkl"
    provenance = dict(parent_sha256=sha(parent), script_sha256=sha(Path(__file__)),
                      round_size=BLOCKS, target=TARGET, floor=FLOOR,
                      replay_buffer="reset at round boundaries", fingerprint=fp)
    current = OUT / "checkpoint.pkl"
    if current.exists():
        if read(OUT / "provenance.json") != provenance:
            raise RuntimeError("Continuation provenance changed.")
        origin = current
    else:
        OUT.mkdir(exist_ok=True)
        (OUT / "models").mkdir(exist_ok=True)
        atomic_json(OUT / "provenance.json", provenance)
        origin = parent
    state = load_checkpoint(origin, meta["config"], fp)
    historical = pd.read_csv(SOURCE / "online_scores.csv").reward
    assert len(historical) == BLOCKS and (historical == -200).all()
    assert BLOCKS <= len(state["rewards"]) <= TARGET
    np.testing.assert_array_equal(historical, state["rewards"][:BLOCKS])
    assert state["model"].impl.device == "cuda:0" and len(state["initial_returns"]) == 10
    return cfg, state


def save(state, status):
    rewards = state["rewards"]
    n = len(rewards)
    save_checkpoint(OUT / "checkpoint.pkl", state)
    ix = np.arange(n)
    atomic_csv(OUT / "online_scores.csv", pd.DataFrame(dict(
        round=1 + ix // BLOCKS, block=1 + ix % BLOCKS, reward=rewards)))
    atomic_json(OUT / "progress.json", dict(status=status, completed_blocks=n,
                target_blocks=TARGET, completed_rounds=n // BLOCKS, training_steps=n * 200,
                floor_window=FLOOR, last_100_mean=float(np.mean(rewards[-100:]))))


def main():
    cfg, state = restore()
    rewards, model = state["rewards"], state["model"]
    env, eval_env = state["envs"]
    explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
    logger = NoopAdapterFactory()
    improved = np.flatnonzero(np.asarray(rewards) > -200)
    last_good = int(improved[-1]) + 1 if improved.size else None
    try:
        if len(rewards) == TARGET or (last_good is not None and len(rewards) - last_good >= FLOOR):
            save(state, "complete" if len(rewards) == TARGET else "stopped_at_floor")
            return
        for offset in range(len(rewards), TARGET):
            rnd, i = divmod(offset, BLOCKS)
            if i == 0:
                state["buffer"] = d3rlpy.dataset.ReplayBuffer(
                    buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size), env=env)
            model.fit_online(env=env, buffer=state["buffer"], explorer=explorer,
                             n_steps=cfg.max_episode_len, logger_adapter=logger, show_progress=False)
            reward = evaluate_online(model, env, eval_env, cfg)
            rewards.append(reward)
            if reward > -200:
                last_good = len(rewards)
            floor = last_good is not None and len(rewards) - last_good >= FLOOR
            point = i + 1
            if point in (290, BLOCKS) or floor:
                path = OUT / "models" / f"round_{rnd+1:02d}_block_{point}.d3"
                tmp = path.with_suffix(".tmp.d3")
                model.save(str(tmp))
                tmp.replace(path)
            if floor or point % 50 == 0 or point in (1, 290, BLOCKS):
                status = ("complete" if len(rewards) == TARGET else
                          "stopped_at_floor" if floor else "running")
                save(state, status)
                if status != "running":
                    break
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
