"""Audit original-protocol runs, then score frozen policies on common resets.

No policy optimization. The held-out Qwen responses and the linear probe each
use different data from the first ten trajectories used to fit the networks.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_prompt_data import joined, neighbor_predictions
from analyze_step5_features import model_steps
from compare_pretrain_repeats import fixed_start_results
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_csv
from prompt_pair import (ARMS, BASE, CACHE, DATA, EXTRA, ROOT, SEEDS, STEPS, digest,
                         ensure, load_group, read, save, table)
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from run_step5_short import location
from step5_probes import Probes, make_bank
from train import ExperimentConfig, load_pretrained_ddqn
from train_prompt_pair import inputs, train_dir


def audit_run(arm, seed, total, limit):
    parent = train_dir(arm, seed, limit)
    offline = parent / "offline"
    om = read(offline / "provenance.json")
    data = inputs(arm, limit)
    for group in ("files", "dependencies"):
        for file, sha in om["fingerprint"][group].items():
            ensure(digest(ROOT / file) == sha, f"code mismatch: {file}")
    ensure(om["fingerprint"]["corpus"] == transition_corpus_sha256(data) and
           om["fingerprint"]["protocol"] == digest(DATA / "protocol.json") and
           om["fingerprint"]["collection"] == digest(DATA/f"{arm}0.npz") and
           om["fingerprint"]["runner"] == digest(ROOT/"train_prompt_pair.py") and
           om["transitions"] == data.transition_count and om["seed"] == seed and
           om["interval"] == 200 and om["updates"] == 3000 and om["batch"] == 256 and
           om["gamma"] == .99 and om["lr"] == 5e-5 and
           om["pretrain_seed_reset_after_data_construction"] and
           om["fingerprint"]["transition_format"] == "author_shift", "offline protocol mismatch")
    for key, expected in om["models"].items():
        ensure(expected == digest(offline / f"model_{key}.d3"), "offline model mismatch")
    curves = {}
    for end in ([290] if total == 290 else [290, 1000]):
        folder = parent / f"b{end}"
        ready = read(folder/"provenance.json")
        checks = read(folder/"progress.json")
        ensure(checks["completed"] == end and checks["status"] == "complete" and
               checks["grad_step"] == 3000 + 200*end - 258 and checks["online_seed"] == seed+10000 and
               checks["target_update_interval"] == 200 and checks["seed"] == seed and
               checks["arm"] == arm and checks["transition_limit"] == limit, "incomplete or wrong run")
        for file, key in (("checkpoint.pkl","checkpoint_sha256"),("curve.csv","curve_sha256"),
                          (f"models/b{end}.d3","model_sha256")):
            ensure(digest(folder/file) == checks[key], f"modified {file}")
        fp = ready["fingerprint"]
        ensure(all(fp[k] == v for k,v in om["fingerprint"].items()) and
               all(checks[k] == v for k,v in ready["config"].items()) and
               fp["offline_sha256"] == digest(offline / "provenance.json") and
               fp["initial_sha256"] == om["models"]["3000"], "wrong initialization")
        if end == 290:
            expected = read(location("llm",seed,1) / "provenance.json")
            ensure(ready["buffer_count"] == 0 and ready["ready_rng"] == expected["ready_rng"] and
                   ready["start_rng"] == expected["start_rng"] and ready["start_step"] == 3000 and
                   ready["start_model_sha256"] == digest(folder / "models/b0.d3"), "initial state")
            ensure(digest(folder/"models/b1.d3") == ready["start_model_sha256"],
                   "model changed before the first gradient update")
            before = initial_state(offline / "model_3000.d3")
            reloaded = initial_state(folder / "models/b0.d3")
            for key in ("q_funcs", "targ_q_funcs"):
                ensure(all(torch.equal(value,reloaded[key][k]) for k,value in before[key].items()), "b0 weights")
        else:
            ensure(ready["buffer_count"] > 0 and ready["start_step"] == 60742 and
                   fp["parent"] == digest(parent / "b290/checkpoint.pkl"), "continuation history")
        curve = pd.read_csv(folder/"curve.csv")
        np.testing.assert_array_equal(curve.point, np.arange(1, len(curve)+1))
        ensure(curve.phase.tolist() == ["prefix"] * 10 + ["online"] * end and
               curve.reward.sum() == checks["score"], "wrong evaluation sequence or sum")
        np.testing.assert_array_equal(curve.loc[curve.phase=="prefix","reward"], -np.array(data.episode_lengths))
        values = curve.loc[curve.phase == "online","reward"].to_numpy(dtype=float)
        ensure(len(values) == end and np.all((values >= -200) & (values <= -1)), "invalid scores")
        if end > 290:
            np.testing.assert_array_equal(values[:290], curves[290])
        curves[end] = values
    return parent, curves[total]


def summarize(values):
    hits = np.flatnonzero(np.convolve(values, np.ones(10), mode="valid") >= -1700)
    better = np.flatnonzero(values > -200)
    return dict(n=len(values), mean_return=values.mean(), sum_return=values.sum(),
                gain_above_floor=(values+200).sum(), last50=values[-50:].mean(),
                count_above_floor=len(better), first_above_floor=int(better[0]+1) if len(better) else None,
                hit_170=int(hits[0]+10) if len(hits) else None)


def score_labels(actual, predicted):
    matrix = np.bincount(3*actual+predicted, minlength=9).reshape(3,3)
    sums = matrix.sum(axis=1)
    lr = [matrix[k,k]/sums[k] if sums[k] else np.nan for k in (0,2)]
    return dict(states=len(actual), matches=matrix.trace(), agreement=matrix.trace()/len(actual),
                left_recall=lr[0], right_recall=lr[1], balanced_lr=np.mean(lr),
                **{f"true{i}_pred{j}":matrix[i,j] for i in range(3) for j in range(3)})


def fixed(model, sha):
    folder = CACHE / "fixed"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sha}.csv"
    manifest = path.with_suffix(".json")
    code = digest(ROOT/"compare_pretrain_repeats.py")
    if (path.exists() and manifest.exists() and read(manifest) ==
            dict(table=digest(path), model=sha, code=code)):
        report = pd.read_csv(path)
    else:
        report = fixed_start_results(model, "prompt").drop(columns="run")
        atomic_csv(path, report)
        save(manifest, dict(table=digest(path), model=sha, code=code))
    np.testing.assert_array_equal(report.seed, np.arange(100000,100064))
    np.testing.assert_array_equal(report.left+report.coast+report.right,-report.reward)
    ensure(((report.reward == -200) | report.success).all(), "invalid timeout")
    return report.rename(columns={"seed":"eval_seed"})


def reference_actions(held, target, limit):
    data = inputs(target, limit)
    train = dict(observations=data.observations, next_observations=data.next_observations,
                 actions=data.actions)
    x = held["observations"]
    for method, pred in [("always_right", np.full(len(x),2,dtype=int)),
                         ("knn5", neighbor_predictions(train,x,False)),
                         ("knn5_shifted", neighbor_predictions(train,x,True))]:
        yield dict(reference=target, method=method, **score_labels(held["actions"],pred))


@torch.no_grad()
def run(total=290, matched=False, partial=False):
    enforce_environment(ExperimentConfig(seed=SEEDS[0], device="cuda"))
    counts = {a: len(load_group(a,0)["actions"]) for a in ARMS}
    ensure(not matched or counts["A"] != counts["B"], "already equal budgets")
    limits = {a: (min(counts.values()) if matched and counts[a] > min(counts.values()) else 0)
              for a in ARMS}
    out = BASE / ("matched" if matched else "analysis") / f"b{total}"
    out.mkdir(exist_ok=True,parents=True)
    ensure(not partial or not (out/"actions.csv").exists(), "use the complete analysis for this result")
    held = {} if partial else {a:joined(a,(1,2)) for a in ARMS}
    if held:
        table(out/"teacher_controls.csv", [r for a in ARMS for r in reference_actions(held[a],a,limits[a])])
    probes = Probes(make_bank())
    summaries, training, fixed_results, features, teacher, archives = [], [], [], [], [], []
    for seed in SEEDS:
        for arm in ARMS:
            folder, values = audit_run(arm, seed, total, limits[arm])
            print("checking", arm, seed, total, flush=True)
            spec = dict(arm=arm,seed=seed)
            training.extend(dict(**spec,block=i, reward=v) for i,v in enumerate(values,1))
            summary = dict(**spec, transitions=limits[arm] or counts[arm], **summarize(values))
            for block in STEPS + (EXTRA if total == 1000 else ()):
                path = folder / ("b290" if block <= 290 else "b1000") / f"models/b{block}.d3"
                sha = digest(path)
                grad = model_steps(initial_state(path))
                ensure(grad == 3000+max(0,200*block-258), "unexpected update count")
                model = load_pretrained_ddqn(path, DEVICE)
                ensure(model.impl.device == DEVICE, "CUDA required")
                info = dict(**spec,block=block)
                archives.append(dict(**info,grad=grad,path=path.relative_to(ROOT).as_posix(),sha256=sha))
                # Intermediate snapshots are exploratory. At b1, the empty
                # replay buffer has not produced a gradient update yet.
                if block != 1:
                    report = fixed(model,sha)
                    if block in {0,290,500,1000}:
                        summary[f"goals_b{block}"] = int(report.success.sum())
                        summary[f"fixed_return_b{block}"] = float(report.reward.mean())
                    fixed_results.append(report.assign(**info))
                for ref, batch in held.items():
                    pred = model.predict(batch["observations"]).reshape(-1)
                    teacher.append(dict(**info,reference=ref,**score_labels(batch["actions"],pred)))
                _, h, q = probes.extract(model)
                ensure(np.isfinite(q).all(), "non-finite values")
                features.append(dict(**info,**probes.ridge(h),**probes.q_metrics(q)))
            summaries.append(summary)
    by_seed = pd.DataFrame(summaries)
    control,treatment = [by_seed[by_seed.arm==a].set_index("seed") for a in ARMS]
    diffs = []
    for key in ("mean_return","gain_above_floor","last50",f"goals_b{total}",f"fixed_return_b{total}"):
        delta = treatment[key]-control[key]
        diffs.append(dict(metric=key,A=control[key].mean(),B=treatment[key].mean(),
                          mean_diff=delta.mean(),sd_diff=delta.std(ddof=1),
                          wins=int((delta>0).sum()), ties=int((delta==0).sum()),losses=int((delta<0).sum()),
                          **{f"delta_{s}":float(delta[s]) for s in SEEDS}))
    table(out/"paired.csv", diffs)
    table(out/"by_seed.csv", summaries)
    table(out/"online.csv", training)
    table(out/"features.csv", features)
    table(out/"models.csv", archives)
    if teacher:
        table(out/"actions.csv", teacher)
    fixed_df = pd.concat(fixed_results, ignore_index=True)
    ensure(fixed_df.groupby("eval_seed").start.apply(lambda col: col.max()-col.min()).max()<1e-10,
           "fixed starts differ")
    atomic_csv(out/"fixed.csv",fixed_df)
    by_model = fixed_df.groupby(["arm","seed","block"]).agg(
        starts=("start","size"), goals=("success","sum"), mean_return=("reward","mean"),
        mean_peak=("peak","mean"), best_peak=("peak","max"),
        left=("left","sum"), coast=("coast","sum"), right=("right","sum")).reset_index()
    ensure((by_model.starts == 64).all(), "wrong number of resets")
    atomic_csv(out/"fixed_by_model.csv",by_model)
    save(out/"verification.json",dict(episodes_held_out=0 if partial else 20, blocks=total,
         runs=10, snapshots=len(archives), test_episodes=len(fixed_df), counts=counts, matched=matched,
         files={p.name:digest(p) for p in sorted(out.glob("*.csv"))},
         sources={p:digest(ROOT/p) for p in ("analyze_prompt_runs.py","analyze_prompt_data.py",
                                              "train_prompt_pair.py","step5_probes.py",
                                              "compare_pretrain_repeats.py","prompt_pair.py")}))
    print(by_seed.to_string(index=False))
    print(pd.DataFrame(diffs).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--total", type=int, choices=(290,1000), default=290)
    p.add_argument("--matched",action="store_true")
    p.add_argument("--partial",action="store_true",help="only use the first ten teacher episodes")
    args = p.parse_args()
    run(args.total,args.matched,args.partial)
