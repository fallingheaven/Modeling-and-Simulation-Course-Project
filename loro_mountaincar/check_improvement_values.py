"""Post-hoc initial-state Q calibration for the completed 32B comparison.

Reuse step 5's exact single-state query and the existing 64-start greedy returns.
No training, action sampling, new rollouts or model selection.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_step5_values import GAMMA, observed_return, query
from experiment_state import atomic_csv
from improvement_data import OUT, ROOT, SEEDS, dest
from prompt_pair import digest, ensure, read, rows, save
from run_step5_boundary import enforce_environment
from train import ExperimentConfig
from train_archive32 import folder, run_path, seeds

HERE = OUT / "archive32" / "values"
METHODS = ("R", "RD", "RBC", "Rstd", "RDstd", "RBCstd")
MARKS = (10, 50, 100, 200, 270)
RESETS = np.arange(100000, 100064)
KEY = ["arm", "seed", "block", "eval_seed"]


def inputs(arm, seed):
    initial = seed in SEEDS and not arm.endswith("std")
    if initial:
        test = OUT / "tests" / f"{arm}_{seed}"
        run = dest(arm, seed)
        evaluator = ROOT / "evaluate_improvements.py"
    else:
        test = folder(arm, seed) / "tests"
        run = run_path(arm, seed)
        evaluator = ROOT / "evaluate_archive32.py"
    meta = read(test / "summary.json")
    ensure(meta["arm"] == arm and meta["seed"] == seed and meta["blocks"] == 270, "run ID")
    ensure(meta["evaluator"] == digest(evaluator) and
           meta["source"] == digest(run / "curve.csv"), "evaluation origin")
    for name in ("fixed", "models"):
        ensure(meta["files"][name] == digest(test / (name + ".csv")), "evaluation file")
    models = pd.read_csv(test / "models.csv").set_index("block", verify_integrity=True)
    fixed = pd.read_csv(test / "fixed.csv", float_precision="round_trip")
    ensure(fixed.success.dtype == bool and fixed.arm.eq(arm).all() and fixed.seed.eq(seed).all(),
           "fixed-start labels")
    for block in MARKS:
        row = models.loc[block]
        path = run / "models" / f"b{block}.d3"
        ensure(row.arm == arm and row.seed == seed and row.scheduled == 1 and
               path == ROOT / row.path and digest(path) == row.sha256, "model identity")
        f = fixed[fixed.block == block].reset_index(drop=True)
        np.testing.assert_array_equal(f.eval_seed, RESETS)
        np.testing.assert_array_equal(-f.reward, f.left + f.coast + f.right)
        ensure(f.reward.between(-200, -1).all() and (f.success | f.reward.eq(-200)).all(),
               "MountainCar rewards")
        yield path, row.sha256, f
        

def summarize(frame, keys):
    return frame.groupby(keys, sort=False).agg(
        trials=("q", "size"), reached=("success", "sum"),
        q_mean=("q", "mean"), discounted_mean=("discounted", "mean"),
        bias=("error", "mean"), mae=("absolute", "mean"),
        positive=("positive", "sum"), positive_on_success=("positive_on_success", "sum"),
    ).reset_index()


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true", help="read existing predictions without GPU queries or writes")
    args = cli.parse_args()
    inv = ROOT / "results/step7_gpu251"
    ensure(digest(inv / "analysis_files.csv") == read(inv / "inventory.json")["analysis_files_sha256"],
           "step 5 inventory")
    sha = {r["path"]: r["sha256"] for r in rows(inv / "analysis_files.csv")}
    query_hash = digest(ROOT / "analyze_step5_values.py")
    ensure(sha["analyze_step5_values.py"] == query_hash and GAMMA == .99, "reference query")
    origin = dict(source=digest(Path(__file__)), query=query_hash, gamma=GAMMA,
                  marks=list(MARKS), starts=len(RESETS))
    if args.verify:
        manifest = read(HERE / "audit.json")
        ensure(manifest["origin"] == origin, "changed audit")
        for name, expected in manifest["hashes"].items():
            ensure(digest(HERE / name) == expected, "changed " + name)
        previous = pd.read_csv(HERE / "starts.csv", float_precision="round_trip")
        saved = previous.set_index(KEY, verify_integrity=True)
    else:
        enforce_environment(ExperimentConfig(device="cuda"))
        HERE.mkdir(exist_ok=True, parents=True)
    all_rows, starts, snapshots = [], None, {}
    for arm in METHODS:
        ordered = seeds(arm) if arm.endswith("std") else (*SEEDS, *seeds(arm))
        for s in ordered:
            for path, model_hash, f in inputs(arm, s):
                snapshots[path.relative_to(ROOT).as_posix()] = model_hash
                if starts is None:
                    starts = f.start.to_numpy()
                np.testing.assert_array_equal(f.start, starts)
                t = f[KEY + ["start", "success", "reward"]].copy()
                if args.verify:
                    z = saved.loc[pd.MultiIndex.from_frame(t[KEY])]
                    acts, q = z.action.to_numpy(), z.q.to_numpy()
                else:
                    acts, q = query(path, starts, single=True)
                ensure(np.isin(acts, [0, 1, 2]).all() and np.isfinite(q).all(), "invalid Q")
                used = f[["left", "coast", "right"]].to_numpy()[np.arange(len(f)), acts]
                ensure((used > 0).all(), "first action absent from trajectory")
                g = observed_return(f.reward)
                np.testing.assert_allclose(g, -np.cumsum(GAMMA ** np.arange(200))[-f.reward.astype(int)-1])
                t = t.assign(action=acts, q=q, discounted=g, error=q-g, absolute=np.abs(q-g),
                             positive=q>0, positive_on_success=(q>0) & f.success)
                all_rows.append(t)
        print(arm, "seeds", len(ordered), flush=True)
    df = pd.concat(all_rows, ignore_index=True)
    ensure(len(snapshots) == 225 and len(df) == 14400 and not df.duplicated(KEY).any(), "coverage")
    by_seed = summarize(df, KEY[:3])
    groups = summarize(df, ["arm", "block"])
    split = np.where(df.seed.isin(SEEDS), "initial", "confirm")
    cohorts = summarize(df.assign(cohort=split), ["cohort", "arm", "block"])
    files = {"starts.csv": df, "by_seed.csv": by_seed, "groups.csv": groups, "cohorts.csv": cohorts}
    for name, frame in files.items():
        path = HERE / name
        if args.verify:
            original = pd.read_csv(path, float_precision="round_trip")
            pd.testing.assert_frame_equal(original, frame, check_dtype=False, atol=1e-10, rtol=1e-10)
        else:
            atomic_csv(path, frame)
    audit = dict(origin=origin, models=snapshots, hashes={k: digest(HERE / k) for k in files})
    if args.verify:
        ensure(manifest == audit, "audit mismatch")
    else:
        save(HERE / "audit.json", audit)
    print(groups[groups.block == 270].round(3).to_string(index=False))
    print("Validated", len(snapshots), "snapshots and", len(df), "start values.")


if __name__ == "__main__":
    main()
