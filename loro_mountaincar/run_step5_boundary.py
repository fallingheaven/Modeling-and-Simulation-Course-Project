"""Paired counterfactuals at full online segment boundaries (local trusted state)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import random
from pathlib import Path

import d3rlpy
import numpy as np
import pandas as pd
import torch
from d3rlpy.logging import NoopAdapterFactory

from compare_step4_gpu import BLOCKS, ROOT, SEED, VERSIONS, check, sha
from compare_step4_matrix import OUTPUT as MATRIX, SEEDS, locate
from experiment_state import atomic_csv, atomic_json, fingerprint, load_checkpoint, save_checkpoint
from train import ExperimentConfig, evaluate_online, resolve_device

BASE = ROOT / "results/step5_gpu251"
ARMS = {"llm": "LLM", "random": "Random", "policy": "On-policy pretrain"}
WIDTH = 290
DEVICE = "cuda:0"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def enforce_environment(cfg):
    fp = fingerprint(cfg)
    check(resolve_device(cfg.device) == DEVICE, "CUDA required")
    check(torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090", "GPU")
    check(fp["versions"] == VERSIONS and fp["torch_threads"] == 16, "environment")
    return fp


def initial_state(path):
    # Only project-owned .d3 files. Preserve Adam step tensors on CPU, as in fit.
    data = pickle.loads(path.read_bytes())
    check(data["version"] == VERSIONS["d3rlpy"], "d3rlpy version")
    return torch.load(io.BytesIO(data["torch"]), weights_only=True, map_location="cpu")


def verify_model(model, weights, step):
    mods = model.impl.modules
    check(model.impl.device == DEVICE and model.grad_step == step, "device/step")
    for name in ("q_funcs", "targ_q_funcs"):
        actual = getattr(mods, name).state_dict()
        check(actual.keys() == weights[name].keys(), "network structure")
        for key, tensor in actual.items():
            check(str(tensor.device) == DEVICE and torch.equal(tensor.cpu(), weights[name][key]),
                  "weight " + key)
    saved, current = weights["optim"], mods.optim.state_dict()
    check(current["param_groups"] == saved["param_groups"], "Adam parameter groups")
    check(current["state"].keys() == saved["state"].keys(), "Adam state keys")
    for k, values in current["state"].items():
        check(values["step"].item() == step, "Adam step")
        for key, tensor in values.items():
            check(torch.equal(tensor.cpu(), saved["state"][k][key]), "Adam " + key)
            if key != "step":
                check(str(tensor.device) == DEVICE, "Adam device")


def reload_offline(model, path):
    weights = initial_state(path)
    for name in ("q_funcs", "targ_q_funcs", "optim"):
        getattr(model.impl.modules, name).load_state_dict(weights[name])
    # d3rlpy 2.6.1 .d3 stores the optimizer but omits LearnableBase._grad_step.
    model._grad_step = 3000
    verify_model(model, weights, 3000)


def source(arm, seed):
    label = ARMS[arm]
    path, method, _ = locate(label, seed)
    meta = read(path / "metadata.json")
    cfg = ExperimentConfig(**meta["config"])
    fp = meta["fingerprint"]
    ref = read(MATRIX / "sources.json")[f"{label}/{seed}"]
    check(cfg.method == method and cfg.seed == seed and cfg.protocol == "author", "identity")
    check(cfg.pretrain_steps == 3000 and cfg.pretrain_episodes == 10
          and cfg.max_episode_len == 200 and cfg.pretrain_target_update_interval == 200,
          "configuration")
    check(meta["status"] == "complete" and meta["online_blocks"] == BLOCKS, "parent length")
    check(fp["transition_format"] == "author_shift" and
          fp["pretrain_seed_reset_after_data_construction"] is True, "data protocol")
    check(fp == ref["fingerprint"] and fp["resolved_device"] == DEVICE, "fingerprint")
    for key, val in enforce_environment(cfg).items():
        check(fp[key] == val, "parent dependency " + key)
    for name, key in [("metadata.json", "metadata_sha256"),
                      ("models/round_01.d3", "model_sha256"),
                      ("curve_points.csv", "curve_sha256")]:
        check(sha(path / name) == ref[key], name)
    return path, meta, cfg


def rng_signature(envs):
    # Compare states without consuming any draws.
    h = hashlib.sha256()
    for obj in [random.getstate(), np.random.get_state(),
                *(env.np_random.bit_generator.state for env in envs)]:
        h.update(pickle.dumps(obj, protocol=5))
    for tensor in [torch.get_rng_state(), *torch.cuda.get_rng_state_all()]:
        h.update(tensor.cpu().numpy().tobytes())
    return h.hexdigest()


def new_buffer(env, cfg):
    return d3rlpy.dataset.ReplayBuffer(
        buffer=d3rlpy.dataset.FIFOBuffer(limit=cfg.buffer_size), env=env
    )


def workdir(arm, seed, segment, mode):
    return BASE / "boundaries" / f"{arm}_{seed}" / f"r{segment}_{mode}"


def prepare(arm, seed, segment, mode):
    original, meta, cfg = source(arm, seed)
    if segment == 2:
        parent = original
        model_file = parent / "models/round_01.d3"
        parent_cfg, parent_fp = meta["config"], meta["fingerprint"]
    else:
        parent = workdir(arm, seed, segment - 1, "carry")
        prev = read(parent / "progress.json")
        check(prev["status"] == "complete" and prev["completed"] == BLOCKS, "incomplete parent")
        provenance = read(parent / "provenance.json")
        parent_cfg, parent_fp = provenance["config"], provenance["fingerprint"]
        model_file = parent / "models/b5990.d3"
        check(prev["checkpoint_sha256"] == sha(parent / "checkpoint.pkl"), "parent checkpoint")
        check(prev["model_sha256"] == sha(model_file), "parent model hash")
        check(parent_cfg == dict(arm=arm, seed=seed, segment=segment-1, mode="carry",
                                 blocks=BLOCKS), "parent identity")
    target = BLOCKS if (seed == SEED and mode == "carry") else WIDTH
    config = dict(arm=arm, seed=seed, segment=segment, mode=mode, blocks=target)
    inputs = dict(**enforce_environment(cfg), runner=sha(Path(__file__)),
                  parent=parent.relative_to(ROOT).as_posix(),
                  parent_sha256=sha(parent / "checkpoint.pkl"),
                  parent_model_sha256=sha(model_file),
                  initial_sha256=sha(original / "models/initial.d3"),
                  resolved_device=DEVICE)
    out = workdir(arm, seed, segment, mode)
    provenance = out / "provenance.json"
    ckpt = out / "checkpoint.pkl"
    if ckpt.is_file():
        record = read(provenance)
        check(record["config"] == config and record["fingerprint"] == inputs, "resume provenance")
        state = load_checkpoint(ckpt, config, inputs)
        return out, state, cfg
    old = load_checkpoint(parent / "checkpoint.pkl", parent_cfg, parent_fp)
    model, envs = old["model"], old["envs"]
    check(len(old["rewards"]) == BLOCKS, "parent rewards")
    np.testing.assert_array_equal(pd.read_csv(parent / "online_scores.csv").reward, old["rewards"])
    np.testing.assert_array_equal(old["initial_returns"], [-200.] * 10)
    verify_model(model, initial_state(model_file), model.grad_step)
    start_rng = rng_signature(envs)
    if mode == "reset":
        reload_offline(model, original / "models/initial.d3")
    check(start_rng == rng_signature(envs), "model selection consumed RNG")
    buffer = new_buffer(envs[0], cfg)
    check(buffer.transition_count == 0, "nonempty buffer")
    state = dict(config=config, fingerprint=inputs, model=model, envs=envs, buffer=buffer,
                 rewards=[], initial_returns=old["initial_returns"], start_step=model.grad_step)
    record = dict(config=config, fingerprint=inputs, start_step=model.grad_step,
                  initial_rng_sha256=start_rng, ready_rng_sha256=rng_signature(envs),
                  initial_returns=state["initial_returns"], buffer_count=buffer.transition_count)
    if out.exists():
        check(provenance.is_file() and read(provenance) == record, "nonempty directory")
    (out / "models").mkdir(parents=True, exist_ok=True)
    atomic_json(provenance, record)
    save_checkpoint(ckpt, state)
    return out, state, cfg


def publish(out, state, status):
    rewards = state["rewards"]
    n = len(rewards)
    model = state["model"]
    fields = state["config"]
    save_checkpoint(out / "checkpoint.pkl", state)
    atomic_csv(out / "online_scores.csv", pd.DataFrame(dict(
        block=np.arange(1, n+1), reward=rewards)))
    record = dict(**fields, completed=n, status=status, grad_step=model.grad_step,
                  first_online=rewards[0] if n else None, last100=np.mean(rewards[-100:]) if n else None,
                  paper_300=sum(state["initial_returns"])+sum(rewards[:WIDTH]) if n >= WIDTH else None)
    if status == "complete":
        record.update(model_sha256=sha(out / f"models/b{n}.d3"),
                      checkpoint_sha256=sha(out / "checkpoint.pkl"),
                      curve_sha256=sha(out / "online_scores.csv"))
    atomic_json(out / "progress.json", record)


def run(arm, seed, segment, mode, stop=None):
    check(segment == 2 or (seed == SEED and 3 <= segment <= 5), "invalid segment")
    out, state, cfg = prepare(arm, seed, segment, mode)
    model, (env, evaluation) = state["model"], state["envs"]
    try:
        goal = state["config"]["blocks"]
        n = len(state["rewards"])
        if n == goal:
            if read(out / "progress.json")["status"] != "complete":
                publish(out, state, "complete")
            return
        limit = min(stop, goal) if stop else goal
        check(n < limit, "checkpoint beyond requested stop")
        explorer = d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon)
        logger = NoopAdapterFactory()
        publish(out, state, "running")
        for i in range(n+1, limit+1):
            model.fit_online(env=env, buffer=state["buffer"], explorer=explorer,
                             n_steps=cfg.max_episode_len, logger_adapter=logger, show_progress=False)
            state["rewards"].append(evaluate_online(model, env, evaluation, cfg))
            if i in (1, 10, 50, 100, 200, WIDTH, 500, 1000, 2500, BLOCKS):
                path = out / f"models/b{i}.d3"
                tmp = path.with_suffix(".tmp.d3")
                model.save(str(tmp))
                tmp.replace(path)
            if i == 1 or i % 50 == 0 or i in (WIDTH, limit):
                status = "complete" if i == goal else ("paused" if i == limit else "running")
                publish(out, state, status)
    finally:
        env.close()
        evaluation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=list(ARMS))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("mode", choices=["carry", "reset"])
    parser.add_argument("--segment", type=int, default=2, choices=[2, 3, 4, 5])
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    run(args.arm, args.seed, args.segment, args.mode, args.stop)
