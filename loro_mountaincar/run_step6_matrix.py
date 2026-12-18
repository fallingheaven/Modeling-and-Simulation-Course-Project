"""Five short GPU rounds for a selected cell of the verified trajectory matrix."""
import argparse
from pathlib import Path

import numpy as np

from audit_step6_cache import BASE
from experiment_state import atomic_json, load_checkpoint, save_checkpoint
from prepare_step6 import DATASETS, STEPS, init_file, offline_dir
from run_step5_boundary import (DEVICE, ROOT, SEED, check, enforce_environment, initial_state,
                                new_buffer, read, rng_signature, sha, verify_model)
from run_step5_short import OFFSET, block, location, publish, snapshot
from train import (ExperimentConfig, double_dqn_config, make_env_pair, seed_everything)

REUSED = ("7b",10,3000)
GRID = [(size,n,step) for size,n in DATASETS for step in STEPS]
JOBS = [item for item in GRID if item != REUSED]


def tag(size,n,step):
    return f"{size}_{n}_{step}"


def cell_dir(item, k):
    if item == REUSED:
        return location("llm", SEED, k)
    return BASE / "local" / tag(*item) / f"r{k}_main"


def prepare(item,k):
    check(item in JOBS and k in range(1,6), "invalid or reused cell")
    size,n,step = item
    cfg = ExperimentConfig(device="cuda",seed=SEED+OFFSET,method="llm-author-shift",
                           episodes=300,pretrain_steps=step,pretrain_episodes=n)
    config = dict(arm=tag(*item), size=size, episodes=n, offline_steps=step, seed=SEED,
                  online_seed=cfg.seed, segment=k, mode="main", online_blocks=300-n,
                  target_update_interval=200)
    path = init_file(*item)
    meta = offline_dir(size,n) / "provenance.json"
    prefix = read(meta)["returns"]
    fp = dict(**enforce_environment(cfg), runner=sha(Path(__file__)), resolved_device=DEVICE,
              boundary_lib=sha(ROOT / "run_step5_boundary.py"),
              short_lib=sha(ROOT / "run_step5_short.py"),
              offline_record_sha256=sha(meta), initial_sha256=sha(path))
    out = cell_dir(item,k)
    if k > 1:
        prev = cell_dir(item,k-1)
        last = read(prev / "progress.json")
        prior = read(prev / "provenance.json")
        fp["parent_sha256"] = sha(prev / "checkpoint.pkl")
        check(last["status"] == "complete" and last["checkpoint_sha256"] == fp["parent_sha256"]
              and prior["config"] == dict(config,segment=k-1)
              and prior["fingerprint"]["runner"] == fp["runner"], "history")
    if (out / "checkpoint.pkl").is_file():
        return out, load_checkpoint(out / "checkpoint.pkl", config, fp), cfg
    check(not out.exists() or not any(out.iterdir()), "partial cell")
    (out / "models").mkdir(parents=True)
    if k == 1:
        seed_everything(cfg.seed)
        envs = make_env_pair(cfg,cfg.seed)
        envs[0].action_space.seed(cfg.seed)
        before = rng_signature(envs)
        model = double_dqn_config(cfg,200).create(device=DEVICE)
        model.build_with_env(envs[0])
        weights = initial_state(path)
        for name in ("q_funcs","targ_q_funcs","optim"):
            getattr(model.impl.modules,name).load_state_dict(weights[name])
        model._grad_step = step
        verify_model(model, weights, step)
        seed_everything(cfg.seed)
        check(before == rng_signature(envs), "init RNG")
    else:
        state = load_checkpoint(prev / "checkpoint.pkl", prior["config"], prior["fingerprint"])
        envs, model = state["envs"], state["model"]
        before = rng_signature(envs)
        verify_model(model, initial_state(prev / f"models/b{300-n}.d3"), last["grad_step"])
    check(model.config.target_update_interval == 200 and model.impl.device == DEVICE, "agent")
    replay = new_buffer(envs[0],cfg)
    ready = rng_signature(envs)
    if k == 1:
        reference = read(location("llm",SEED,1) / "provenance.json")
        check(ready == reference["ready_rng"], "unmatched reference RNG")
    init = out / "models/b0.d3"
    snapshot(init,model)
    atomic_json(out / "provenance.json", dict(
        config=config, fingerprint=fp, start_step=model.grad_step,
        initial_returns=prefix, buffer_count=replay.transition_count, start_rng=before,
        ready_rng=ready, start_model_sha256=sha(init)))
    state = dict(config=config,fingerprint=fp,envs=envs,model=model,buffer=replay,
                 initial_returns=prefix,rewards=[])
    save_checkpoint(out / "checkpoint.pkl",state)
    return out, state, cfg


def run(item, k, stop=None):
    out, state, cfg = prepare(item, k)
    try:
        rewards = state["rewards"]
        n = len(rewards)
        total = state["config"]["online_blocks"]
        if n == total:
            if read(out / "progress.json")["status"] != "complete":
                publish(out,state,"complete")
            return
        limit = min(stop or total, total)
        check(limit > n, "stop behind current point")
        publish(out,state,"running")
        for i in range(n+1,limit+1):
            rewards.append(block(state["model"],state["envs"],state["buffer"],cfg))
            if i in (1,10,50,100,200,270,total):
                snapshot(out / f"models/b{i}.d3",state["model"])
            if i in (1,270,limit) or i%50 == 0:
                publish(out,state,"complete" if i == total else "paused" if i == limit else "running")
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cell", choices=[tag(*item) for item in JOBS])
    cli.add_argument("--stop", type=int, help="pause the first round at this online block")
    args = cli.parse_args()
    item = next(item for item in JOBS if tag(*item) == args.cell)
    for k in range(1, 2 if args.stop else 6):
        run(item,k,args.stop)
