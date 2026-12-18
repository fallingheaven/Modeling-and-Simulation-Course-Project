"""Regenerate exact greedy trajectories at preselected snapshots without updating the student."""
import argparse
from pathlib import Path
import warnings

import gymnasium as gym
import numpy as np
import torch

from analyze_step5_features import model_steps
from improvement_data import OUT, ROOT, SEEDS
from prompt_pair import digest, ensure, read, rows, save
from reset_adam import ARMS, BASE, MORE, paths, reference, validate
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from train import ExperimentConfig, load_pretrained_ddqn
from train_archive32 import HEADS, folder, run_path

STARTS = np.arange(100000, 100064)
MARKS = (0, 2, 3, 5, 10, 20, 50, 100, 200, 270)
COMMON = (0, 10, 50, 100, 200, 270)
HEAD_MARKS = (0, 10, 50, 270)
STORE = BASE / "tracks"


def study_groups():
    for arm in ("RBC", "M7BC", "RD", "M7D", "R", "M7"):
        for seed in SEEDS:
            yield arm, seed
    for arm in ("RBC", "RD", "R"):
        for seed in MORE:
            yield arm, seed


def conditions(kind):
    if kind == "head":
        for name in HEADS:
            for seed in SEEDS:
                yield name[4:], seed
    else:
        yield from study_groups()


def marks(kind, arm, seed):
    if kind == "head":
        return HEAD_MARKS
    if kind == "keep" and arm == "R" and seed == SEEDS[0]:
        return COMMON
    return MARKS


def recorded(kind, arm, seed):
    if kind == "head":
        name = "Head" + arm
        ref = run_path(name, seed)
        tests = folder(name, seed) / "tests"
    else:
        name = arm
        ref, tests, _ = paths(arm, seed)
        reference(arm, seed)
    audit = read(OUT / "comparison/audit.json")
    stamp = read(tests / "summary.json")
    ensure(digest(tests / "summary.json") == audit["inputs"][f"{name}_{seed}"]
           and stamp["arm"] == name and stamp["seed"] == seed and
           stamp["source"] == digest(ref / "curve.csv"), "reference trial")
    for k in ("fixed", "models"):
        ensure(stamp["files"][k] == digest(tests / (k+".csv")), "reference readout")
    expected = {}
    for r in rows(tests / "fixed.csv"):
        b = int(r["block"])
        expected.setdefault(b, []).append(r)
    models = {int(r["block"]):r["sha256"] for r in rows(tests / "models.csv")}
    ensure(set(expected)==set(models) and models[0]==models[1], "wrong archive snapshots")
    return ref, expected, models


def check_record(t, expected):
    obs, acts, steps, reached = (t[k] for k in ("states", "actions", "steps", "success"))
    ensure(obs.shape==(64,201,2) and acts.shape==(64,200) and steps.shape==reached.shape==(64,),
           "trajectory shape")
    ensure(obs.dtype==np.float32 and reached.dtype==np.bool_ and (steps>0).all() and (steps<=200).all(),
           "invalid return")
    np.testing.assert_array_equal(t["starts"], STARTS)
    valid = np.arange(201)[None,:] <= steps[:,None]
    np.testing.assert_array_equal(np.isfinite(obs).all(axis=2), valid)
    np.testing.assert_array_equal((acts >= 0) & (acts <= 2), valid[:,1:])
    ensure((reached | (steps==200)).all(), "failure before horizon")
    if expected is None:
        return
    np.testing.assert_array_equal([int(r["eval_seed"]) for r in expected], STARTS)
    def same(col, result):
        np.testing.assert_array_equal(result, [float(r[col]) for r in expected])
    same("start", obs[:,0,0].astype(float))
    same("peak", np.nanmax(obs[:,:,0], axis=1).astype(float))
    same("reward", -steps)
    np.testing.assert_array_equal(reached, [r["success"] == "True" for r in expected])
    for j, key in enumerate(("left", "coast", "right")):
        same(key, (acts==j).sum(axis=1))


@torch.no_grad()
def rollouts(model_path):
    # Single state per call, as in the original fixed-start evaluation.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message="You are using .*torch.load.*")
        model = load_pretrained_ddqn(model_path, DEVICE)
    ensure(model.impl.device == DEVICE and model.config.gamma == .99
           and model.config.target_update_interval == 200 and model.config.reward_scaler is None, "config")
    env = gym.make("MountainCar-v0")
    obs = np.full((64,201,2), np.nan, dtype=np.float32)
    actions = np.full((64,200), -1, dtype=np.int8)
    steps = np.zeros(64, dtype=np.int32)
    success = np.zeros(64, dtype=bool)
    try:
        for j, reset in enumerate(STARTS):
            x, _ = env.reset(seed=int(reset))
            obs[j,0] = x
            for i in range(200):
                a = int(model.predict(x[None,:])[0])
                x, reward, goal, limit, _ = env.step(a)
                ensure(reward == -1, "unexpected reward")
                obs[j,i+1], actions[j,i] = x, a
                if goal or limit:
                    success[j], steps[j] = goal, i+1
                    break
    finally:
        env.close()
    return dict(starts=STARTS, states=obs, actions=actions, steps=steps, success=success)


def track_path(kind, arm, seed, b):
    # Before the first parameter update, the original and reset policies are identical.
    sub = "keep" if kind=="reset" and b==0 else kind
    return STORE / sub / f"{arm}_{seed}" / f"b{b}.npz"


def load_track(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def job(kind, arm, seed, verify=False):
    code = digest(Path(__file__))
    if kind == "reset":
        ref, _, base = paths(arm, seed)
        validate(arm, seed, deep=True)
        hashes = {int(k):v for k,v in read(base/"schedule.json")["models"].items()}
        expected = {}
    else:
        base, expected, hashes = recorded(kind, arm, seed)
    counts = {}
    new = 0
    for b in marks(kind,arm,seed):
        path = track_path(kind,arm,seed,b)
        tag = path.with_suffix(".json")
        route = "keep" if kind=="reset" and b==0 else kind
        original = kind=="reset" and b==0
        model = (ref if original else base) / f"models/b{b}.d3"
        sha = digest(model)
        if original:
            ensure(sha == read(base / "provenance.json")["fingerprint"]["initial_sha256"],
                   "wrong reference alias")
        elif b in hashes:
            ensure(hashes[b]==sha, "registered weight changed")
        elif kind=="reset" or b in COMMON:
            raise ValueError("missing scheduled weight")
        stamp = dict(code=code, kind=route, arm=arm, seed=seed, block=b,
                     model=model.relative_to(ROOT).as_posix(), sha256=sha)
        if not tag.exists():
            ensure(not verify and not original, "missing trajectory " + str(path))
            states = initial_state(model)
            count = model_steps(states) if states["optim"]["state"] else 0
            ensure(count == (3000 if kind=="keep" else 0) + max(0,200*b-258), "step")
            t = rollouts(model)
            check_record(t, expected.get(b))
            ensure(digest(model)==sha, "model changed during readout")
            path.parent.mkdir(exist_ok=True,parents=True)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **t)
            temp.replace(path)
            save(tag, dict(**stamp, table=digest(path)))
            new += 1
        ensure(read(tag) == dict(**stamp,table=digest(path)), "trajectory hash " + str(path))
        t = load_track(path)
        check_record(t, expected.get(b))
        counts[b] = int(t["success"].sum())
    print("TRACK", kind, arm, seed, "new",new, "reached", counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="+", choices=["keep", "head", "reset"])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ready", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        enforce_environment(ExperimentConfig(device="cuda"))
    for kind in args.kind:
        for arm, s in conditions(kind):
            if args.arm and args.arm!=arm or args.seed is not None and args.seed!=s:
                continue
            if kind=="reset" and args.ready:
                flag = paths(arm,s)[2]/"progress.json"
                if not flag.exists() or read(flag)["status"]!="complete":
                    continue
            job(kind,arm,s,args.verify)


if __name__=="__main__":
    main()
