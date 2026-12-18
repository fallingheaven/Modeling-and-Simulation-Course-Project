"""How much of the teacher's state-dependent behavior did the student retain?

Only evaluate existing weights. The two teachers saw different rollouts, so we
also compare both policies on each fixed reference set and on 200 shared states.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from analyze_prompt_data import neighbor_predictions
from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from check_prompt_overlap import state_overlap
from evaluate_teacher14 import arms, verified_results
from probe_prompt_transfer import random_models, same_state
from prompt_pair import ROOT, SEEDS, digest, ensure, read, rows, save, table
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from teacher14_common import (A_BASE, BASE, DATA, LABELS, PANEL, REFERENCE, SELECTION,
                              combined, series, trained)
from train import ExperimentConfig, load_pretrained_ddqn


OUT = BASE/"transfer"


def sources(total):
    for end in ([290,1000] if total == 1000 else [290]):
        listing = verified_results(BASE/f"analysis/b{end}")["models"]
        for r in listing.itertuples():
            if r.block == 1 or (end == 1000 and r.block <= 290):
                continue
            yield r.arm,r.seed,3000,r.block,r.path,r.sha256
    for arm in arms(290):
        for seed in SEEDS:
            folder = trained(arm,seed,"offline")
            meta = folder/"provenance.json"
            fp = read(trained(arm,seed,"b290")/"provenance.json")["fingerprint"]
            ensure(digest(meta)==fp["offline_sha256"],"offline record")
            path = (folder/"model_1000.d3").relative_to(ROOT).as_posix()
            yield arm,seed,1000,0,path,read(meta)["models"]["1000"]
    yield from random_models()


def observations():
    ensure(digest(REFERENCE/"selection.json")==SELECTION,"state selection")
    X = pd.DataFrame(read(REFERENCE/"selection.json"))[["x","v"]].to_numpy(np.float32)
    ensure((len(X),(X[:,1]<0).sum(),(X[:,1]>0).sum())==(200,100,100),"motion strata")
    return X


def reference_sets():
    batches, overlap, controls = {}, [], []
    for ref in LABELS:
        first, held = series(ref,0), combined(ref,(1,2))
        rec, fresh = state_overlap("A",first["observations"],held["observations"])
        rec["arm"] = ref   # C uses the same original A prompt.
        overlap.append(rec)
        batches[ref] = dict(train=first,held_out=held,fresh=fresh)
        y, x = held["actions"],held["observations"]
        ensure(fresh.any(),"all held-out prompts also seen in training")
        for method,pred in (
                ("always_right",np.full(len(y),2,dtype=int)),
                ("knn5",neighbor_predictions(first,x,False)),
                ("knn5_shifted",neighbor_predictions(first,x,True))):
            for split,mask in (("held_out",slice(None)),("new_prompt",fresh)):
                controls.append(dict(reference=ref,split=split,method=method,**score_labels(y[mask],pred[mask])))
    return batches,overlap,controls


def score_student(spec,model,batches):
    for ref, group in batches.items():
        for split in ("train","held_out"):
            d = group[split]
            y = d["actions"]
            for when,obs in (("pre","observations"),("post","next_observations")):
                pred = model.predict(d[obs]).reshape(-1)
                yield dict(**spec,reference=ref,split=split,input=when,**score_labels(y,pred))
                if split == "held_out" and when == "pre":
                    keep = group["fresh"]
                    yield dict(**spec,reference=ref,split="new_prompt",input=when,
                               **score_labels(y[keep],pred[keep]))


def audit_old(choices,scores):
    base = A_BASE/"transfer"
    meta = read(base/"audit.json")
    for key in ("agreement.csv","choices.csv"):
        ensure(meta["files"][key]==digest(base/key),"old controls")
    by_file = {r["path"]:r for r in rows(base/"choices.csv")}
    for q in choices:
        if q["arm"] in ("A","random") and q["block"] <= 290:
            r = by_file[q["path"]]
            ensure(r["actions"]==q["actions"] and r["sha256"]==q["sha256"],"choice mismatch for A/random")
    index = ["arm","seed","offline","block","reference","split","input"]
    check = ["states","matches"]+[f"true{i}_pred{j}" for i in range(3) for j in range(3)]
    old = pd.read_csv(base/"agreement.csv")
    old = old[old.reference=="A"].set_index(index)
    new = pd.DataFrame(scores).set_index(index)
    pd.testing.assert_frame_equal(old[check],new.loc[old.index,check],check_dtype=False)


def score_switches(choices,X):
    ensure(read(PANEL/"audit.json")["files"]["votes.csv"]==digest(PANEL/"votes.csv"),"panel labels")
    votes = pd.read_csv(PANEL/"votes.csv",float_precision="round_trip")
    np.testing.assert_array_equal(votes[["x","v"]].to_numpy(np.float32),X)
    ballots = [votes[[f"{a}_vote{i}" for i in range(3)]].to_numpy() for a in LABELS]
    labels = [z.argmax(1) for z in ballots]
    for z in ballots:
        np.testing.assert_array_equal(z.sum(1),np.full(len(X),5))
    # A 2/2/1 split has no majority. Never break such ties in favor of action 0.
    both = (ballots[0].max(1)>=3) & (ballots[1].max(1)>=3)
    policies = {}
    for q in choices:
        if q["arm"] in LABELS:
            key = (q["seed"],q["offline"],q["block"])
            policies.setdefault(key,{})[q["arm"]] = np.array(list(q["actions"]),int)
    for (seed,steps,block),pair in policies.items():
        for motion,mask in (("left",X[:,1]<0),("right",X[:,1]>0),("all",np.ones(len(X),bool))):
            keep = mask & both
            stats = same_state(labels[0][keep],labels[1][keep],pair["A"][keep],pair["C"][keep])
            yield dict(seed=seed,offline=steps,block=block,motion=motion,
                       excluded=int((mask & ~both).sum()),**stats)


@torch.no_grad()
def run(total):
    enforce_environment(ExperimentConfig(seed=SEEDS[0],device="cuda"))
    X = observations()
    left = X[:,1]<0
    batches,overlap,controls = reference_sets()
    choices, scores = [], []
    for a,s,k,b,path,sha in sources(total):
        spec = dict(arm=a,seed=s,offline=k,block=b)
        file = ROOT/path
        ensure(digest(file)==sha and model_steps(initial_state(file))==k+max(0,200*b-258),"policy audit")
        model = load_pretrained_ddqn(file,DEVICE)
        ensure(model.impl.device==DEVICE,"CUDA required")
        pred = model.predict(X).reshape(-1)
        actions = "".join(map(str,pred))
        ensure(len(actions)==200 and set(actions)<=set("012"),"invalid actions")
        choices.append(dict(**spec,left_when_left=int((pred[left]==0).sum()),
                       right_when_right=int((pred[~left]==2).sum()),actions=actions,path=path,sha256=sha))
        scores.extend(score_student(spec,model,batches))
    audit_old(choices,scores)
    ensure(len(choices)==len(set(c["path"] for c in choices))==5*(7*len(arms(290))+6+(4 if total==1000 else 0)),
           "wrong model count")
    ensure(len(scores)==10*len(choices),"incomplete reference sets")
    changes = list(score_switches(choices,X))
    for key,data in [("choices",choices),("agreement",scores),("changes",changes),
                     ("overlap",overlap),("controls",controls)]:
        table(OUT/f"{key}.csv",data)
    save(OUT/"audit.json",dict(total=total,policies=len(choices),selection=SELECTION,
         labels=digest(PANEL/"votes.csv"),groups={f"C{i}":digest(DATA/f"C{i}.json") for i in range(3)},
         sources={p:digest(ROOT/p) for p in ("analyze_teacher14_actions.py","evaluate_teacher14.py",
                  "probe_prompt_transfer.py","analyze_prompt_runs.py","check_prompt_overlap.py","analyze_prompt_data.py")},
         files={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))}))
    df = pd.DataFrame(scores)
    own = df[(df.reference==df.arm)&(df.split=="held_out")&(df.input=="pre")]
    print(own.groupby(["arm","offline","block"])[["agreement","left_recall","right_recall","balanced_lr"]].mean().round(5))
    print("frozen snapshots",len(choices),"x",len(X),"common states")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total",type=int,choices=(290,1000),default=290)
    run(parser.parse_args().total)
