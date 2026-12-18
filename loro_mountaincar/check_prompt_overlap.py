"""Sensitivity analysis on held-out states with unseen three-decimal prompts.

Use the full original batch for inference, then subset the confusion matrices.
Keep the previously fitted models, trajectories, and primary metrics unchanged.
"""
from collections import Counter

import numpy as np
import torch

from analyze_prompt_data import joined
from analyze_prompt_runs import score_labels
from prompt_pair import ARMS, BASE, ROOT, digest, ensure, load_group, prompt, read, rows, save, table
from run_step5_boundary import DEVICE, enforce_environment
from train import ExperimentConfig, load_pretrained_ddqn


SRC = BASE/"analysis/b290"
OUT = BASE/"overlap"


def state_overlap(arm,train,held):
    raw = {tuple(s) for s in train}
    text = {prompt(arm,s)[1]["content"] for s in train}
    names = [prompt(arm,s)[1]["content"] for s in held]
    fresh = np.array([name not in text for name in names])
    rec = dict(arm=arm,training=len(train),unique_full_train=len(raw),unique_text_train=len(text),
               held=len(held),unique_text_held=len(set(names)),same_raw=sum(tuple(s) in raw for s in held),
               same_text=int((~fresh).sum()),new_text=int(fresh.sum()))
    return rec,fresh


@torch.no_grad()
def main():
    enforce_environment(ExperimentConfig(seed=42069,device="cuda"))
    verification=read(SRC/"verification.json")
    for name in ("models.csv","actions.csv"):
        ensure(digest(SRC/name)==verification["files"][name],"primary metrics")
    expected={(r["arm"],r["seed"],r["block"]):r for r in rows(SRC/"actions.csv") if r["arm"]==r["reference"]}
    batches, stats, scores={}, [], []
    for arm in ARMS:
        held=joined(arm,(1,2))
        x,y=held["observations"],held["actions"]
        counts,fresh=state_overlap(arm,load_group(arm,0)["observations"],x)
        ensure(counts["same_raw"]==0,"duplicate physical state")
        actions=Counter(y[fresh])
        stats.append(dict(**counts,new_left=actions[0],new_coast=actions[1],new_right=actions[2],
                          always_right=actions[2]/int(fresh.sum())))
        batches[arm]=x,y,fresh
    for r in rows(SRC/"models.csv"):
        a=r["arm"]
        if int(r["block"])==1:
            continue
        x,y,mask=batches[a]
        path=ROOT/r["path"]
        ensure(digest(path)==r["sha256"],"different weights")
        model=load_pretrained_ddqn(path,DEVICE)
        ensure(model.impl.device==DEVICE,"inference device")
        actions=model.predict(x).reshape(-1)
        orig=expected[a,r["seed"],r["block"]]
        for field,v in score_labels(y,actions).items():
            ensure(np.isclose(v,float(orig[field]),rtol=0,atol=1e-12),"primary check: "+field)
        scores.append(dict(arm=a,seed=r["seed"],block=r["block"],**score_labels(y[mask],actions[mask])))
    ensure(len(scores)==60,"expected six different checkpoints per run")
    table(OUT/"states.csv",stats)
    table(OUT/"fresh.csv",scores)
    save(OUT/"audit.json",dict(script=digest(ROOT/"check_prompt_overlap.py"),
        primary=digest(SRC/"verification.json"),files={f.name:digest(f) for f in sorted(OUT.glob("*.csv"))}))
    print(stats)


if __name__=="__main__":
    main()
