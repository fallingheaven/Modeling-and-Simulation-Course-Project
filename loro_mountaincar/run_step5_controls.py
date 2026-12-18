"""Matched target-update and feature-transfer controls on the original five seeds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from compare_step4_matrix import SEEDS, locate
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_json, load_checkpoint, save_checkpoint
from run_step5_boundary import (ARMS, BASE, BLOCKS, DEVICE, ROOT, SEED, check,
                                enforce_environment, initial_state, new_buffer, publish,
                                read, rng_signature, sha, source, verify_model)
from run_step5_short import block, snapshot
from train import (OFFICIAL_DATA, ExperimentConfig, double_dqn_config,
                   make_env_pair, seed_everything)

INTERVAL = ("online200", "mix200")
TRANSFER = (["freeze_untrained"] +
            [f"{op}_{src}" for op in ("freeze", "tune") for src in ARMS])


def folder(arm, seed):
    return BASE / "controls" / f"{arm}_{seed}"


def weights_hash(net):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode("utf-8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fresh(cfg):
    seed_everything(cfg.seed)
    model = double_dqn_config(cfg, 200).create(device=DEVICE)
    envs = make_env_pair(cfg, cfg.seed)
    model.build_with_env(envs[0])
    return model, envs


def existing_init(arm, seed):
    if seed == SEED:
        return None  # Dec 2 archive for this seed retained only the final model
    if arm == "mix200":
        return locate("LORO-mix", seed)[0] / "models/initial.d3"
    return ROOT / f"results/gpu_ablation_6000_resumable/onpolicy__seed{seed}/models/initial.d3"


def prepare(arm, seed):
    out = folder(arm, seed)
    frozen = arm.startswith("freeze_")
    mix = arm == "mix200"
    transfer = arm in TRANSFER
    cfg = ExperimentConfig(method=arm, device="cuda", seed=seed, runs=1, episodes=6000,
                           pretrain_steps=0, online_target_update_interval=200)
    total = BLOCKS if arm in INTERVAL else 1000
    config = dict(arm=arm, seed=seed, blocks=total, target_update_interval=200,
                  frozen=frozen, interval_control=not transfer)
    fp = dict(**enforce_environment(cfg), runner=sha(Path(__file__)),
              boundary_lib=sha(ROOT / "run_step5_boundary.py"),
              short_lib=sha(ROOT / "run_step5_short.py"), resolved_device=DEVICE)
    if mix:
        fp["dataset_sha256"] = sha(ROOT / OFFICIAL_DATA)
    if transfer and arm != "freeze_untrained":
        parent, _, _ = source(arm.split("_", 1)[1], seed)
        origin = parent / "models/initial.d3"
        fp["encoder_source"] = origin.relative_to(ROOT).as_posix()
        fp["source_sha256"] = sha(origin)
    if (out / "checkpoint.pkl").exists():
        state = load_checkpoint(out / "checkpoint.pkl", config, fp)
        return out, state, cfg
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    model, envs = fresh(cfg)
    original = existing_init(arm, seed)
    if original is not None:
        verify_model(model, initial_state(original), 0)
    modules = model.impl.modules
    net = modules.q_funcs[0]
    raw_hash = weights_hash(net)
    if "encoder_source" in fp:
        weights = initial_state(origin)["q_funcs"]
        prefix = "0._encoder."
        net.encoder.load_state_dict({k[len(prefix):]: v for k, v in weights.items()
                                     if k.startswith(prefix)})
        modules.targ_q_funcs.load_state_dict(modules.q_funcs.state_dict())
    if frozen:
        net.encoder.requires_grad_(False)
    check(model.grad_step == 0 and not modules.optim.state, "optimizer must be fresh")
    check(weights_hash(net) == weights_hash(modules.targ_q_funcs[0]), "target init")
    buffer = new_buffer(envs[0], cfg)
    if mix:
        data = load_mdp_dataset(ROOT / OFFICIAL_DATA)
        for episode in data.episodes[:10]:
            buffer.append_episode(episode)
    check(buffer.transition_count == (2000 if mix else 0), "initial replay")
    (out / "models").mkdir(parents=True)
    init_file = out / "models/b0.d3"
    snapshot(init_file, model)
    record = dict(config=config, fingerprint=fp, buffer_count=buffer.transition_count,
                  initial_rng_sha256=rng_signature(envs), raw_network_sha256=raw_hash,
                  head_sha256=weights_hash(net._fc), encoder_sha256=weights_hash(net.encoder),
                  initial_model_sha256=sha(init_file), start_step=0, optimizer_empty=True,
                  matched_archive=original.relative_to(ROOT).as_posix() if original else None)
    atomic_json(out / "provenance.json", record)
    state = dict(config=config, fingerprint=fp, envs=envs, model=model, buffer=buffer,
                 rewards=[], initial_returns=[], start_step=0)
    save_checkpoint(out / "checkpoint.pkl", state)
    return out, state, cfg


def save(out, state, status):
    publish(out, state, status)
    # This family has no display prefix; the shared progress writer labels
    # 290 online points paper_300. Replace that field with a precise label.
    p = out / "progress.json"
    record = read(p)
    record["online_290"] = record.pop("paper_300")
    atomic_json(p, record)


def run(arm, seed, stop=None):
    out, state, cfg = prepare(arm, seed)
    model = state["model"]
    try:
        goal = state["config"]["blocks"]
        n = len(state["rewards"])
        frozen = state["config"]["frozen"]
        provenance = read(out / "provenance.json")
        net = model.impl.modules.q_funcs[0]
        if n == goal:
            if read(out / "progress.json")["status"] != "complete":
                save(out, state, "complete")
            return
        if frozen:
            net.encoder.requires_grad_(False)
        limit = min(stop or goal, goal)
        check(n < limit, "stop behind checkpoint")
        save(out, state, "running")
        for i in range(n+1, limit+1):
            r = block(model, state["envs"], state["buffer"], cfg)
            state["rewards"].append(r)
            if i in (1, 10, 50, 100, 200, 290, 300, 500, 1000, 2500, BLOCKS):
                if frozen:
                    check(weights_hash(net.encoder) == provenance["encoder_sha256"],
                          "frozen parameters changed")
                if i >= 10:
                    check(weights_hash(net._fc) != provenance["head_sha256"], "head not updated")
                snapshot(out / f"models/b{i}.d3", model)
            if i in (1, 290, limit) or i % 50 == 0:
                save(out, state, "complete" if i == goal else
                     "paused" if i == limit else "running")
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=[*INTERVAL, *TRANSFER])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    run(args.arm, args.seed, args.stop)
