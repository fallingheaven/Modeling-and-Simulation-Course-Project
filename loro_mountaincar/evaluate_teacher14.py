"""Audit the C14 training runs. Reuse the published A evaluations by hash."""
import argparse

import numpy as np
import pandas as pd
import torch

from analyze_prompt_runs import audit_run, summarize
from analyze_step5_features import model_steps
from compare_pretrain_repeats import fixed_start_results
from experiment_state import atomic_csv
from prompt_pair import ROOT, SEEDS, digest, ensure, read, save, table
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from step5_probes import Probes, make_bank
from teacher14_common import A_BASE, BASE, BLOCKS, CACHE, DATA, LONG, inputs, trained, weights
from train import ExperimentConfig, load_pretrained_ddqn
from train_teacher14 import all_floor, events, finished, settings


def arms(total):
    choices = ["A", "C"]
    if total == 290 and sum(read(DATA/"C0.json")["lengths"]) < 2000:
        choices.append("Aeq")
    return choices


def verified_results(folder):
    meta = read(folder/"verification.json")
    for name, sha in meta["files"].items():
        ensure(digest(folder/name) == sha, f"modified results: {name}")
    for name, sha in meta["sources"].items():
        ensure(digest(ROOT/name) == sha, f"changed evaluation: {name}")
    return {key: pd.read_csv(folder/f"{key}.csv", float_precision="round_trip")
            for key in ("models", "features", "fixed")}


def audit(arm, seed, total):
    old = None
    off = trained(arm,seed,"offline")
    om = read(off/"provenance.json")
    if arm == "A":
        old = audit_run("A",seed,290,0)[1]
        if total == 290:
            return old
    data, _, fp = settings(arm,seed)
    np.testing.assert_array_equal(om["returns"], -np.array(data.episode_lengths))
    if arm != "A":
        ensure(om["fingerprint"] == fp and om["seed"] == seed and om["batch"] == 256
               and om["lr"] == 5e-5 and om["gamma"] == .99 and om["interval"] == 200
               and om["updates"] == 3000 and om["pretrain_seed_reset_after_data_construction"]
               and om["transitions"] == data.transition_count, "offline provenance")
        for n in ("1000","3000"):
            ensure(digest(off/f"model_{n}.d3") == om["models"][n], "offline weights")
    else:
        ensure(om["fingerprint"]["corpus"] == fp["corpus"], "A corpus")
    fp.update(offline_sha256=digest(off/"provenance.json"),initial_sha256=om["models"]["3000"])
    for end in ((290,) if total == 290 else (290,1000)):
        values = np.array(finished(arm,seed,end))
        folder = trained(arm,seed,f"b{end}")
        ready = read(folder/"provenance.json")
        curve = pd.read_csv(folder/"curve.csv")
        np.testing.assert_array_equal(curve.point,np.arange(1,end+11))
        np.testing.assert_array_equal(curve.reward[:10],om["returns"])
        np.testing.assert_array_equal(ready["initial_returns"],om["returns"])
        if end == 290:
            a = read(trained("A",seed,"b290")/"provenance.json")
            ensure(ready["start_step"] == 3000 and ready["buffer_count"] == 0 and
                   all(ready[k] == a[k] for k in ("start_rng","ready_rng")), "unpaired initial state")
            ensure(ready["start_model_sha256"] == digest(weights(arm,seed,0)) ==
                   digest(weights(arm,seed,1)) == om["models"]["3000"], "changed before b2")
            old = values
        else:
            np.testing.assert_array_equal(values[:290],old)
            fp["parent"] = digest(trained(arm,seed,"b290")/"checkpoint.pkl")
            ensure(ready["buffer_count"] > 0 and ready["start_step"] == 60742 and
                   ready["start_rng"] == ready["ready_rng"] and
                   ready["start_model_sha256"] == digest(folder/"models/b290.d3") ==
                   digest(weights(arm,seed,290)), "lost continuation state")
        if end == 1000 or arm != "A":
            ensure(ready["fingerprint"] == fp, "online provenance")
    return values


def fixed(model, sha):
    where = CACHE/"fixed"
    where.mkdir(parents=True,exist_ok=True)
    path = where/f"{sha}.csv"
    ref = path.with_suffix(".json")
    key = dict(model=sha, code=digest(ROOT/"compare_pretrain_repeats.py"), device=DEVICE)
    if path.exists() and ref.exists() and read(ref) == dict(**key, table=digest(path)):
        return pd.read_csv(path, float_precision="round_trip")
    frame = fixed_start_results(model, "C14").drop(columns="run").rename(columns={"seed":"eval_seed"})
    atomic_csv(path,frame)
    save(ref,dict(**key,table=digest(path)))
    return frame


def check_fixed(frame):
    np.testing.assert_array_equal(frame.eval_seed,np.arange(100000,100064))
    np.testing.assert_array_equal(frame.left+frame.coast+frame.right,-frame.reward)
    ensure(((frame.reward == -200) | frame.success).all() and frame.reward.between(-200,-1).all(),
           "fixed test rewards")


def paired(df,total):
    tested = df[df.arm == "C"].set_index("seed")
    for arm in ("A","Aeq"):
        if arm not in set(df.arm):
            continue
        ref = df[df.arm == arm].set_index("seed")
        ensure(list(tested.index) == list(ref.index) == list(SEEDS), "different seeds")
        for name in ("mean_return","gain_above_floor","last50","best10","count_above_floor",
                     f"goals_b{total}",f"fixed_return_b{total}"):
            diff = tested[name]-ref[name]
            yield dict(control=arm,metric=name,ref=ref[name].mean(),C=tested[name].mean(),
                       mean_diff=diff.mean(),sd_diff=diff.std(ddof=1),wins=int((diff>0).sum()),
                       ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                       **{f"delta_{seed}":diff[seed] for seed in SEEDS})


def extract(frame,arm,seed,block):
    return frame[(frame.arm == arm) & (frame.seed == seed) & (frame.block == block)].reset_index(drop=True)


def first_crossings(arm,seed,values):
    marks = events(values)
    for b in sorted(set(marks.values())):
        path = weights(arm,seed,b)
        meta = read(path.parent.parent/f"event_b{b}.json")
        names = [k for k,v in marks.items() if b==v]
        ensure(meta["block"]==b and meta["names"]==names and meta["reward"]==values[b-1] and
               meta["model_sha256"]==digest(path) and meta["grad_step"]==model_steps(initial_state(path))
               ==3000+max(0,200*b-258), "first crossing")
        model = load_pretrained_ddqn(path,DEVICE)
        ensure(model.impl.device==DEVICE,"CUDA required")
        frame = fixed(model,meta["model_sha256"])
        check_fixed(frame)
        yield frame.assign(arm=arm,seed=seed,block=b,trigger="+".join(names),
                           online_reward=values[b-1],sha256=meta["model_sha256"])


@torch.no_grad()
def run(total):
    enforce_environment(ExperimentConfig(seed=SEEDS[0],device="cuda"))
    ensure(total == 290 or all_floor(), "not eligible for extension")
    out = BASE/f"analysis/b{total}"
    out.mkdir(parents=True,exist_ok=True)
    reuse = verified_results((A_BASE if total == 290 else BASE)/"analysis/b290")
    probes = Probes(make_bank())
    stats, curves, fixed_rows, features, models = [], [], [], [], []
    crossings = []
    counts = {arm:inputs(arm).transition_count for arm in arms(total)}
    for seed in SEEDS:
        for arm in counts:
            vals = audit(arm,seed,total)
            spec = dict(arm=arm,seed=seed)
            print(arm,seed,total,round(float(vals.mean()),4),flush=True)
            row = dict(**spec,transitions=counts[arm],**summarize(vals),
                       best10=np.convolve(vals,np.ones(10),"valid").max()/10)
            curves.extend(dict(**spec,block=i,reward=v) for i,v in enumerate(vals,1))
            for block in BLOCKS + (LONG if total == 1000 else ()):
                info = dict(**spec,block=block)
                path = weights(arm,seed,block)
                sha = digest(path)
                grad = model_steps(initial_state(path))
                ensure(grad == 3000+max(0,200*block-258), "update count")
                archive = dict(**info,grad=grad,path=path.relative_to(ROOT).as_posix(),sha256=sha)
                models.append(archive)
                if block <= 290 and (arm == "A" or total == 1000):
                    part = {k:extract(frame,arm,seed,block) for k,frame in reuse.items()}
                    ensure(part["models"].to_dict("records")==[archive] and len(part["features"])==1,
                           "invalid archive")
                    features.extend(part["features"].to_dict("records"))
                    report = part["fixed"]
                else:
                    model = load_pretrained_ddqn(path, DEVICE)
                    ensure(model.impl.device == DEVICE, "CUDA required")
                    _, h, q = probes.extract(model)
                    ensure(np.isfinite(q).all(), "non-finite predictions")
                    features.append(dict(**info,**probes.ridge(h),**probes.q_metrics(q)))
                    if block != 1:
                        report = fixed(model,sha).assign(**info)
                if block != 1:
                    check_fixed(report)
                    fixed_rows.append(report)
                    if block in (0,290,500,1000):
                        row[f"goals_b{block}"] = int(report.success.sum())
                        row[f"fixed_return_b{block}"] = report.reward.mean()
            stats.append(row)
            crossings.extend(first_crossings(arm,seed,vals))
    diffs = list(paired(pd.DataFrame(stats),total))
    frame = pd.concat(fixed_rows,ignore_index=True)
    ensure(frame.groupby("eval_seed").start.apply(lambda x:x.max()-x.min()).max()<1e-10,
           "different initial states")
    summary = frame.groupby(["arm","seed","block"]).agg(
        starts=("start","size"), goals=("success","sum"), mean_return=("reward","mean"),
        mean_peak=("peak","mean"), best_peak=("peak","max"),
        left=("left","sum"), coast=("coast","sum"), right=("right","sum")).reset_index()
    ensure((summary.starts==64).all() and len(summary)==len(models)-len(stats), "fixed evaluation count")
    atomic_csv(out/"fixed.csv",frame)
    atomic_csv(out/"fixed_by_model.csv",summary)
    event_data = pd.concat(crossings,ignore_index=True) if crossings else pd.DataFrame(
        columns=[*frame.columns,"trigger","online_reward","sha256"])
    atomic_csv(out/"first_crossings.csv",event_data)
    for key, data in [("models",models),("by_seed",stats),("online",curves),("paired",diffs),
                      ("features",features)]:
        table(out/f"{key}.csv",data)
    save(out/"verification.json",dict(blocks=total,counts=counts,runs=len(stats),snapshots=len(models),
         test_episodes=len(frame),sources={name:digest(ROOT/name) for name in (
            "evaluate_teacher14.py","train_teacher14.py","teacher14_common.py","analyze_prompt_runs.py",
            "analyze_step5_features.py","step5_probes.py","compare_pretrain_repeats.py")},
         files={p.name:digest(p) for p in sorted(out.glob("*.csv"))}))
    print(pd.DataFrame(diffs).round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--total",type=int,choices=(290,1000),default=290)
    run(cli.parse_args().total)
