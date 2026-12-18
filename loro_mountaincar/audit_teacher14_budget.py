"""Account for generation, offline updates and online interactions separately."""
import argparse
import ast
from datetime import datetime
import re

import pandas as pd

from experiment_state import atomic_csv
from evaluate_teacher14 import arms
from prompt_pair import ROOT, SEEDS, digest, ensure, read, rows, save, table
from teacher14_common import A_BASE, BASE, CACHE, PANEL, REFERENCE, trained
from train_teacher14 import finished


def logged_cost(arm,seed,end):
    log = CACHE/f"{arm}_{seed}_{end}.log"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    stamps, epochs = [], []
    for line in lines:
        if "Parameters " in line and "params=" in line:
            stamps.append(datetime.strptime(line[:19],"%Y-%m-%d %H:%M.%S"))
        if "epoch=" in line and " metrics={" in line:
            m = re.search(r"metrics=(\{.+\}) step=(\d+)$",line)
            ensure(m and int(m[2])==200*(len(epochs)+1),"offline log")
            epochs.append(200*ast.literal_eval(m[1])["time_step"])
    previous = 290 if end==1000 else 0
    ensure(len(stamps)==(end-previous)+(not previous) and len(epochs)==(0 if previous else 15)
           and lines[-1].startswith(f"{arm} {seed} {end} complete "),"job log")
    # Use the same timing interval as A. For b1000 only time the continuation.
    return sum(epochs),(stamps[-1]-stamps[0 if previous else 2]).total_seconds(),digest(log)


def training(end):
    path = A_BASE/"costs/training.csv"
    ensure(read(path.parent/"audit.json")["files"][path.name]==digest(path),"A times")
    old = {int(q["seed"]):q for q in rows(path) if q["arm"]=="A"}
    for seed in SEEDS:
        for arm in arms(end):
            vals = finished(arm,seed,end)
            previous = 290 if end==1000 else 0
            offline = read(trained(arm,seed,"offline")/"provenance.json")
            if arm=="A" and not previous:
                q=old[seed]
                t1,t2,sha = float(q["offline_step_seconds"]),float(q["seconds_blocks_2_to_289"]),q["log_sha256"]
            else:
                t1,t2,sha = logged_cost(arm,seed,end)
            yield dict(arm=arm,seed=seed,from_block=previous+1,to_block=end,
                       previously_archived=int(arm=="A" and end==290),
                       teacher_steps=offline["transitions"],offline_updates=0 if previous else 3000,
                       online_interactions=(end-previous)*200,online_updates=(end-previous)*200-(0 if previous else 258),
                       evaluation_interactions=int(-sum(vals[previous:])),offline_step_seconds=t1,
                       online_seconds=t2,timed_from=291 if previous else 2,timed_through=end-1,log_sha256=sha)


def generation():
    batches = pd.read_csv(BASE/"teachers/costs.csv")
    ensure(len(batches)==6,"main batches")
    for a in ["A","C"]:
        for split,ids in [("train",[0]),("held_out",[1,2])]:
            part = batches[(batches.arm==a)&(batches.group.isin(ids))]
            yield dict(arm=a,split=split,actions=int(part.transitions.sum()),calls=int(part.calls.sum()),
                       output_tokens=int(part.out_tokens.sum()),seconds=part.seconds.sum())
        if a=="A":
            calls = pd.concat([pd.read_csv(REFERENCE/("calls.csv" if i==1 else f"repeats/r{i}_calls.csv"))
                               for i in range(1,6)],ignore_index=True)
            calls = calls[calls.arm=="A"]
        else:
            calls = pd.concat([pd.read_csv(PANEL/f"r{i}_calls.csv") for i in range(1,6)],ignore_index=True)
        ensure(len(calls)==100,"panel batches")
        yield dict(arm=a,split="panel",actions=1000,calls=len(calls),output_tokens=int(calls.tokens.sum()),
                   seconds=calls.seconds.sum())


def run(total):
    out = BASE/"costs"
    records = list(training(290))
    if total==1000:
        records.extend(training(total))
    table(out/"training.csv",records)
    table(out/"inference.csv",list(generation()))
    curve = pd.read_csv(BASE/f"analysis/b{total}/online.csv")
    if total==1000 and "Aeq" in arms(290):
        primary = pd.read_csv(BASE/"analysis/b290/online.csv")
        curve = pd.concat([curve,primary[primary.arm=="Aeq"]],ignore_index=True)
    above = curve[curve.reward>-200].copy()
    above["gain"] = 200+above.reward
    atomic_csv(out/"above_floor.csv",above)
    times = pd.DataFrame(records)
    ensure(times.evaluation_interactions.sum()==-curve.reward.sum() and
           times.online_interactions.sum()==200*len(curve),"online budget")
    save(out/"audit.json",dict(total=total,script=digest(ROOT/"audit_teacher14_budget.py"),
         files={p.name:digest(p) for p in sorted(out.glob("*.csv"))},early=len(above)))
    print(pd.read_csv(out/"inference.csv").round(2).to_string(index=False))
    print(times.groupby(["to_block","arm"])[["offline_step_seconds","online_seconds"]].median().round(2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total",type=int,choices=(290,1000),default=290)
    run(parser.parse_args().total)
