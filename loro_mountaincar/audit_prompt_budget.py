"""Recompute prompt-pair costs from immutable trajectories and the original worker logs.

Offline seconds are d3rlpy's per-epoch time_step multiplied by 200.
Online time covers the start of block 2 through the start of block 290.
This excludes the pilot's pause between blocks 1 and 2 in both arms.
"""
import ast
from datetime import datetime
import re

import numpy as np

from prompt_pair import (ARMS, BASE, CACHE, ROOT, SEEDS, digest, ensure, read, rows,
                         save, table)


def worker(arm,seed):
    folder = BASE/f"train/{arm}_{seed}"
    path = folder/"b290"
    state = read(path/"progress.json")
    ensure(state["completed"] == 290 and state["status"] == "complete" and
           state["curve_sha256"] == digest(path/"curve.csv"), "incomplete run")
    log = CACHE/f"train_{arm}_{seed}_290.log"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    metrics = []
    stamps = []
    for line in lines:
        if "epoch=" in line and " metrics={" in line:
            match = re.search(r"metrics=(\{.+\}) step=(\d+)$",line)
            ensure(match and int(match[2]) == (len(metrics)+1)*200, "offline log order")
            metrics.append(ast.literal_eval(match[1]))
        if "Parameters " in line and "params=" in line:
            stamps.append(datetime.strptime(line[:19],"%Y-%m-%d %H:%M.%S"))
    ensure(len(metrics)==15 and len(stamps)==291 and
           lines[-1].startswith(f"{arm} {seed} 290 complete "), "worker log incomplete")
    curve = rows(path/"curve.csv")
    prefix = [int(float(r["reward"])) for r in curve if r["phase"]=="prefix"]
    online = [int(float(r["reward"])) for r in curve if r["phase"]=="online"]
    ensure(sum(prefix+online)==state["score"] and len(online)==290 and len(prefix)==10,
           "evaluation budget")
    pre = read(folder/"offline/provenance.json")
    ensure(pre["updates"] == 3000 and pre["transitions"] == -sum(prefix), "offline budget")
    info = dict(arm=arm,seed=seed,teacher_steps=-sum(prefix),offline_updates=pre["updates"],
        offline_step_seconds=sum(200*m["time_step"] for m in metrics),
        online_blocks=len(online),online_interactions=len(online)*200,
        online_updates=state["grad_step"]-pre["updates"],evaluation_interactions=-sum(online),
        seconds_blocks_2_to_289=(stamps[-1]-stamps[2]).total_seconds(),log_sha256=digest(log))
    return info, [dict(arm=arm,seed=seed,block=i,point_with_prefix=i+10,
        reward=r,gain=200+r) for i,r in enumerate(online,1) if r>-200]


def main():
    info, events = [], []
    for seed in SEEDS:
        for arm in ARMS:
            a,e=worker(arm,seed)
            info.append(a)
            events.extend(e)
    ensure(all(r["teacher_steps"]==2000 and r["online_updates"]==57742 and
               r["seconds_blocks_2_to_289"]>0 and r["offline_step_seconds"]>0 for r in info),
           "inconsistent budgets")
    path = BASE/"costs"
    table(path/"training.csv", info)
    if events:
        table(path/"above_floor.csv",events)
    save(path/"audit.json",dict(script=digest(ROOT/"audit_prompt_budget.py"),
         files={p.name:digest(p) for p in sorted(path.glob("*.csv"))},runs=len(info),
         budget={k:sum(r[k] for r in info) for k in ("offline_updates","online_interactions",
                                                      "online_updates","evaluation_interactions")},
         events=len(events)))
    print("training seconds per job (median offline steps, online blocks 2-289)",
          *[round(float(np.median([r[key] for r in info])),2)
            for key in ("offline_step_seconds","seconds_blocks_2_to_289")])
    print(events)


if __name__ == "__main__":
    main()
