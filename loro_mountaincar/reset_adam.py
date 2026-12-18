"""Single-factor continuation from audited DDQN checkpoints. No offline training."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiment_state import load_checkpoint
from improvement_data import ROOT, OUT, SEEDS, dest
from prompt_pair import digest, ensure, read, rows, save
from run_step5_boundary import (DEVICE, enforce_environment, initial_state, new_buffer,
                                reload_offline, rng_signature)
from run_step5_short import block, publish, snapshot
from train import ExperimentConfig, double_dqn_config, make_env_pair, seed_everything
from train_archive32 import CHECK, MATCH, MORE, folder, run_path
from train_improvements import native
from train_teacher14 import events

BASE = OUT / "mechanism"
ARMS = ("RBC", "RD", "R", "M7BC", "M7D", "M7")
TIMES = (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 270)
N = 270
DEPS = ("train.py", "run_step5_short.py", "run_step5_boundary.py", "improvement_data.py",
        "train_improvements.py", "train_archive32.py", "train_teacher14.py",
        "experiment_state.py", "prompt_pair.py", "dataset_utils.py", "mountaincar_core.py")


def cases():
    for batch, models, seeds in (("first", ARMS[:3], SEEDS), ("matched", ARMS[3:], SEEDS),
                                 ("confirm", ARMS[:3], MORE)):
        for arm in models:
            for seed in seeds:
                yield batch, arm, seed


def paths(arm, seed):
    ensure(arm in ARMS and (seed in SEEDS or (seed in MORE and arm in CHECK)), "unknown pair")
    key = f"{arm}_{seed}"
    if arm in CHECK and seed in SEEDS:
        ref, tests = dest(arm, seed), OUT / "tests" / key
    else:
        ref, tests = run_path(arm, seed), folder(arm, seed) / "tests"
    return ref, tests, BASE / "reset" / key


def reference(arm, seed):
    ref, tests, out = paths(arm, seed)
    audit = read(OUT / "comparison/audit.json")
    ensure(audit["complete"] and audit["inputs"][f"{arm}_{seed}"] == digest(tests / "summary.json"),
           "unverified reference")
    meta = read(tests / "summary.json")
    prov = read(ref / "provenance.json")
    source = ref / "models/b0.d3"
    ensure(meta["arm"] == arm and meta["seed"] == seed and meta["blocks"] == N and
           meta["source"] == digest(ref / "curve.csv"), "reference curve")
    ensure(meta["files"]["models"] == digest(tests / "models.csv"), "reference model index")
    first = next(x for x in rows(tests / "models.csv") if int(x["block"]) == 0)
    ensure(digest(source) == first["sha256"] == prov["start_model_sha256"] ==
           prov["fingerprint"]["initial_sha256"], "source differs from offline file")
    ensure(prov["start_step"] == 3000 and prov["buffer_count"] == 0 and
           prov["config"]["target_update_interval"] == 200 and
           prov["config"]["online_seed"] == seed + 10000 and
           prov["initial_returns"] == [-100.] * 30, "wrong initial settings")
    return source, prov, meta, out


def reset_adam(model, source):
    """Clear the parameter-specific state only. DDQN's sync clock stays unchanged."""
    reload_offline(model, source)
    modules = model.impl.modules
    opt = modules.optim
    ensure(type(opt) is torch.optim.Adam and len(opt.state) == 6, "wrong optimizer")
    for values in opt.state.values():
        ensure(set(values) == {"step", "exp_avg", "exp_avg_sq"} and values["step"].item() == 3000,
               "unexpected Adam state")
    opt.state.clear()
    ensure(not opt.state and model.grad_step == 3000, "reset changed DDQN clock")


def check_weights(source, fresh):
    old, new = initial_state(source), initial_state(fresh)
    ensure(old.keys() == new.keys() and set(old) == {"q_funcs", "targ_q_funcs", "optim"}, "module keys")
    for net in ("q_funcs", "targ_q_funcs"):
        ensure(old[net].keys() == new[net].keys() and
               all(torch.equal(v, new[net][k]) for k, v in old[net].items()), "changed weights " + net)
    ensure(old["optim"]["param_groups"] == new["optim"]["param_groups"] and
           len(old["optim"]["state"]) == 6 and not new["optim"]["state"], "changed hyperparameters")
    return max((x - old["targ_q_funcs"][k]).abs().max().item() for k, x in old["q_funcs"].items())


def steps(model, completed):
    expected = max(0, 200 * completed - 258)
    state = model.impl.modules.optim.state
    ensure(model.grad_step == 3000 + expected and len(state) == (6 if expected else 0) and
           all(v["step"].item() == expected for v in state.values()), "optimizer or sync phase")


def prepare(arm, seed):
    source, prov, meta, out = reference(arm, seed)
    cfg = ExperimentConfig(method="llm-author-shift", seed=seed + 10000, device="cuda",
                           pretrain_steps=3000, pretrain_episodes=30, online_target_update_interval=200)
    ensure((cfg.epsilon, cfg.learning_rate, cfg.batch_size, cfg.gamma, cfg.buffer_size,
            cfg.max_episode_len) == (.1, 5e-5, 256, .99, 100000, 200), "settings")
    stack = enforce_environment(cfg)
    ensure(all(stack[k] == prov["fingerprint"][k] for k in ("files", "versions", "torch_threads")),
           "reference environment")
    spec = dict(arm=arm, seed=seed, online_seed=cfg.seed, online_blocks=N,
                target_update_interval=200, variant="reset_adam")
    fp = dict(**stack, runner=digest(Path(__file__)), dependencies={k:digest(ROOT/k) for k in DEPS},
              parent=digest(source.parents[1] / "provenance.json"), initial_sha256=digest(source),
              ref_curve=meta["source"], design=digest(BASE / "design.zh-CN.md"))
    if (out / "checkpoint.pkl").exists():
        state = load_checkpoint(out / "checkpoint.pkl", spec, fp)
        native(state["model"], 200)
        steps(state["model"], len(state["rewards"]))
        ensure(read(out / "provenance.json")["fingerprint"] == fp, "wrong provenance")
        return cfg, out, state
    ensure(not (out / "progress.json").exists(), "missing live checkpoint")
    seed_everything(cfg.seed)
    envs = make_env_pair(cfg, cfg.seed)
    envs[0].action_space.seed(cfg.seed)
    start = rng_signature(envs)
    model = double_dqn_config(cfg, 200).create(device=DEVICE)
    model.build_with_env(envs[0])
    reset_adam(model, source)
    native(model, 200)
    seed_everything(cfg.seed)
    ensure(start == rng_signature(envs) == prov["start_rng"], "unpaired initial RNG")
    replay = new_buffer(envs[0], cfg)
    ensure(replay.transition_count == 0 and rng_signature(envs) == prov["ready_rng"], "replay or online RNG")
    (out / "models").mkdir(parents=True, exist_ok=True)
    first = out / "models/b0.d3"
    snapshot(first, model)
    gap = check_weights(source, first)
    steps(model, 0)
    ensure(rng_signature(envs) == prov["ready_rng"], "snapshot changed RNG")
    sha = digest(first)
    save(out / "provenance.json", dict(config=spec, fingerprint=fp, start_rng=start,
         ready_rng=prov["ready_rng"], buffer_count=0, start_step=3000, adam_step=0,
         reference=source.relative_to(ROOT).as_posix(), start_model_sha256=sha, target_max_gap=gap))
    state = dict(config=spec, fingerprint=fp, model=model, envs=envs, buffer=replay,
                 rewards=[], initial_returns=[], sha={0:sha}, seconds=0.)
    publish(out, state, "running")
    return cfg, out, state


def validate(arm, seed, deep=False):
    source, prov, meta, out = reference(arm, seed)
    status = read(out / "progress.json")
    start = read(out / "provenance.json")
    fp = start["fingerprint"]
    ensure(status["status"] == "complete" and status["completed"] == status["online_blocks"] == N
           and status["grad_step"] == 3000+200*N-258 and status["arm"] == arm and status["seed"] == seed
           and status["online_seed"] == seed+10000 and status["variant"] == "reset_adam", "status")
    ensure(fp["initial_sha256"] == digest(source) and fp["ref_curve"] == meta["source"]
           and fp["runner"] == digest(Path(__file__)) and fp["design"] == digest(BASE/"design.zh-CN.md")
           and all(digest(ROOT/k) == v for k, v in fp["dependencies"].items())
           and fp["parent"] == digest(source.parents[1]/"provenance.json"), "provenance")
    ensure(start["start_rng"] == prov["start_rng"] and start["ready_rng"] == prov["ready_rng"]
           and start["buffer_count"] == start["adam_step"] == 0 and start["start_step"] == 3000,
           "paired stream")
    ensure(digest(out / "curve.csv") == status["curve_sha256"] and
           digest(out / "checkpoint.pkl") == status["checkpoint_sha256"], "curve or checkpoint")
    curve = rows(out / "curve.csv")
    y = [float(r["reward"]) for r in curve]
    ensure([int(r["point"]) for r in curve] == list(range(1,N+1)) and
           all(r["phase"] == "online" for r in curve) and
           all(-200 <= v <= -1 and v.is_integer() for v in y) and sum(y) == status["score"], "curve")
    ensure(y[0] == read(source.parents[1] / "progress.json")["first_online"], "first return")
    info = read(out / "schedule.json")
    marks = {int(k):v for k,v in info["models"].items()}
    ensure(set(marks) == set(TIMES) | set(events(y).values()) and
           marks[0] == marks[1] == start["start_model_sha256"] and marks[N] == status["model_sha256"]
           and info["online_updates"] == N*200-258 and info["seconds"] > 0, "model schedule")
    for b, h in marks.items():
        path = out / f"models/b{b}.d3"
        ensure(digest(path) == h, "snapshot hash")
        if deep:
            data = initial_state(path)
            state = data["optim"]["state"]
            ensure(len(state) == (0 if b<=1 else 6) and
                   all(v["step"].item() == b*200-258 for v in state.values()), "Adam step")
            ensure(all(torch.isfinite(v).all() for key in ("q_funcs","targ_q_funcs")
                       for v in data[key].values()), "invalid network")
    if deep:
        gap = check_weights(source, out / "models/b0.d3")
        ensure(gap == start["target_max_gap"], "changed target")
    return y


def run(arm, seed, stop=N):
    _, _, out = paths(arm, seed)
    status = out / "progress.json"
    if status.exists() and read(status)["status"] == "complete":
        validate(arm, seed)
        print("REUSE", arm, seed, flush=True)
        return
    cfg, out, state = prepare(arm, seed)
    try:
        y = state["rewards"]
        start = len(y)
        ensure(0 < stop <= N and stop >= start, "invalid stopping point")
        model = state["model"]
        t0 = time.monotonic()
        for i in range(start+1, stop+1):
            reward = float(block(model, state["envs"], state["buffer"], cfg))
            ensure(-200 <= reward <= -1 and reward.is_integer(), "invalid greedy return")
            y.append(reward)
            if i == 1:
                ensure(reward == read(paths(arm,seed)[0]/"progress.json")["first_online"], "initial behavior")
            hit = [k for k,b in events(y).items() if b == i]
            if hit or i in TIMES:
                steps(model, i)
                before = rng_signature(state["envs"])
                path = out / f"models/b{i}.d3"
                snapshot(path, model)
                ensure(before == rng_signature(state["envs"]), "non-neutral snapshot")
                state["sha"][i] = digest(path)
            if i in (1,2,5,10,stop) or hit or i%25 == 0:
                steps(model, i)
                state["seconds"] += time.monotonic()-t0
                ended = i == N
                if ended:
                    save(out/"schedule.json", dict(models=state["sha"], seconds=state["seconds"],
                         online_updates=200*N-258, events=events(y)))
                publish(out, state, "complete" if ended else "paused" if i==stop else "running")
                print("STEP", arm, seed, i, round(np.mean(y),3), hit, flush=True)
                t0 = time.monotonic()
        if len(y) == N:
            if read(status)["status"] != "complete":
                publish(out, state, "complete")
            validate(arm, seed)
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--stop", type=int, default=N)
    args = parser.parse_args()
    run(args.arm, args.seed, args.stop)
