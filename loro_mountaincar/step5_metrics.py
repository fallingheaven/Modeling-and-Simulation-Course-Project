"""Scoring and integrity checks shared by the Step 5 read-only reports."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_step4_gpu import curve_metrics
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (BASE, DEVICE, ROOT, SEEDS, WIDTH, VERSIONS, check,
                                initial_state, read, sha)

SUMMARY = BASE / "analysis"


def valid_rewards(rewards, count):
    values = np.asarray(rewards, dtype=float)
    check(values.shape == (count,), "wrong number of points")
    check(np.isfinite(values).all() and ((values >= -200) & (values <= -1)).all()
          and (values == np.floor(values)).all(), "out-of-range reward")
    return values


def display(prefix, online):
    """300 display positions. Online-only metrics always use raw online points."""
    n = len(prefix)
    check(0 <= n < 300 and len(online) >= 300-n, "incomplete display window")
    return np.concatenate((valid_rewards(prefix, n), valid_rewards(online[:300-n], 300-n)))


def summary_window(prefix, online):
    shown = display(prefix, online)
    online = valid_rewards(online, len(online))
    check(len(online) >= WIDTH, "too short")
    return dict(prefix_n=len(prefix), prefix_sum=float(sum(prefix)), score=float(shown.sum()),
                first_online=float(online[0]), online290=float(online[:WIDTH].sum()),
                first10=float(online[:10].mean()), first50=float(online[:50].mean()),
                **curve_metrics(online))


def completed(folder, length, curve, model, runner):
    state = read(folder / "progress.json")
    provenance = read(folder / "provenance.json")
    fp = provenance["fingerprint"]
    for k, v in provenance["config"].items():
        check(state[k] == v, f"configuration {folder}/{k}")
    check(fp["runner"] == sha(ROOT / runner) and fp["versions"] == VERSIONS
          and fp["torch_threads"] == 16 and fp["resolved_device"] == DEVICE, "environment")
    for name in ["boundary", "short"]:
        if name + "_lib" in fp:
            check(fp[name + "_lib"] == sha(ROOT / f"run_step5_{name}.py"), name + " dependency")
    check(state["status"] == "complete" and state["completed"] == length, f"incomplete {folder}")
    for key, filename in [("curve_sha256", curve), ("model_sha256", model),
                          ("checkpoint_sha256", "checkpoint.pkl")]:
        check(state[key] == sha(folder / filename), f"digest {folder}/{filename}")
    return state, provenance


def equal_nested(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_nested(x, b[k]) for k, x in a.items())
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


def same_model(p, q):
    if sha(p) != sha(q):
        check(equal_nested(initial_state(p), initial_state(q)), f"different models {p} and {q}")


def paired_stats(frame, group_by, delta="delta"):
    gb = frame.groupby(group_by, sort=False)
    return gb.agg(n=("seed", "nunique"), mean=(delta, "mean"), sd=(delta, "std"),
                  median=(delta, "median"), least=(delta, "min"), most=(delta, "max"),
                  wins=(delta, lambda x: (x > 0).sum()), ties=(delta, lambda x: (x == 0).sum()),
                  losses=(delta, lambda x: (x < 0).sum())).reset_index()


def matched_pair(a, b, long):
    fields = (["initial_rng_sha256", "ready_rng_sha256"] if long else ["start_rng", "ready_rng"])
    for k in [*fields, "buffer_count", "initial_returns", "fingerprint"]:
        check(a[k] == b[k], "pair mismatch " + k)
    ca, cb = a["config"], b["config"]
    check(all(ca[k] == cb[k] for k in ("arm", "seed", "segment")), "pair identity")
    check(ca["mode"] == ("carry" if long else "main") and cb["mode"] == "reset", "pair mode")
    check(a["buffer_count"] == 0 and a["start_step"] > b["start_step"] == 3000, "pair initialization")
    return dict(arm=ca["arm"], seed=ca["seed"], segment=ca["segment"],
                prior_history=(ca["segment"] - 1) * (5990 if long else WIDTH),
                parent_sha256=a["fingerprint"]["parent_sha256"],
                initial_sha256=a["fingerprint"]["initial_sha256"],
                initial_rng_sha256=a[fields[0]], ready_rng_sha256=a[fields[1]],
                carry_updates=a["start_step"], reset_updates=b["start_step"])


def fixed_eval(path, arm, seed):
    """Isolate expensive 64-start evaluations by local model hash."""
    from compare_pretrain_repeats import fixed_start_results
    from run_step5_boundary import enforce_environment
    from train import ExperimentConfig, load_pretrained_ddqn

    enforce_environment(ExperimentConfig(seed=seed, device="cuda"))
    folder = ROOT / ".runs/step5/fixed"
    folder.mkdir(parents=True, exist_ok=True)
    key = sha(path) + "_" + sha(ROOT / "compare_pretrain_repeats.py")[:10]
    p = folder / f"{key}.csv"
    audit = folder / f"{key}.json"
    if p.is_file() and audit.is_file() and read(audit)["sha256"] == sha(p):
        fixed = pd.read_csv(p)
    else:
        print("Fixed starts", path.relative_to(ROOT), flush=True)
        model = load_pretrained_ddqn(path, DEVICE)
        check(model.impl.device == DEVICE, "inference device")
        fixed = fixed_start_results(model, arm)
        atomic_csv(p, fixed)
        atomic_json(audit, dict(sha256=sha(p), model=sha(path)))
    np.testing.assert_array_equal(fixed.seed, np.arange(100000, 100064))
    np.testing.assert_array_equal(fixed.left + fixed.coast + fixed.right, -fixed.reward)
    valid_rewards(fixed.reward, 64)
    return fixed.assign(run=arm, training_seed=seed, model_sha256=sha(path))
