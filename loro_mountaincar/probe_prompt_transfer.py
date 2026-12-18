"""Compare frozen policies on paired observations. No gradient or environment updates.

First save choices on a fixed, direction-balanced state panel. When the paired
teacher responses arrive, score these choices and check the full trajectory
labels, including the same-source decisions reported by analyze_prompt_runs.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from analyze_prompt_data import joined
from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from prompt_pair import (ARMS, BASE, DATA, ROOT, SEEDS, STEPS, digest, ensure, load_group,
                         read, rows, save, table)
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from train import ExperimentConfig, load_pretrained_ddqn

PANEL = BASE / "state_probe"
ANALYSIS = BASE / "analysis/b290"
ARCHIVE = ROOT / "results/step7_gpu251"
OUT = BASE / "transfer"
BLOCKS = tuple(i for i in STEPS if i != 1)


def random_models():
    index = read(ARCHIVE/"inventory.json")
    for f,k in (("inventory","manifest"), ("model_snapshots","model_snapshots")):
        ensure(digest(ARCHIVE/f"{f}.csv") == index[f"{k}_sha256"], "archived index changed")
    hashes = {r["path"]: r["sha256"] for r in rows(ARCHIVE/"model_snapshots.csv")}
    runs = {int(q["seed"]):q for q in rows(ARCHIVE/"inventory.csv")
            if (q["group"],q["arm"],q["mode"],q["segment"]) == ("short","random","main","1")}
    ensure(set(runs) == set(SEEDS), "archived random controls")
    for seed, record in runs.items():
        rel = record["path"]
        path = ROOT / rel / "provenance.json"
        ensure(digest(path) == record["provenance_sha256"], "archived provenance")
        old = read(path)
        ensure(old["start_step"] == 3000 and old["buffer_count"] == 0
               and old["config"]["online_blocks"] == 290
               and old["config"]["online_seed"] == seed+10000
               and old["config"]["target_update_interval"] == 200, "archived settings")
        for a in ARMS:
            new = read(BASE/f"train/{a}_{seed}/b290/provenance.json")
            ensure(all(old[k] == new[k] for k in ("ready_rng","start_rng","start_step","buffer_count")),
                   "unmatched starting conditions")
        for b in BLOCKS:
            name = f"{rel}/models/b{b}.d3"
            yield ("random",seed,3000,b,name,hashes[name])


def sources():
    check = read(ANALYSIS/"verification.json")
    ensure(digest(ANALYSIS/"models.csv") == check["files"]["models.csv"], "snapshot index")
    for r in rows(ANALYSIS/"models.csv"):
        if int(r["block"]) in BLOCKS:
            yield (r["arm"],int(r["seed"]),3000,int(r["block"]),r["path"],r["sha256"])
    for arm in ARMS:
        for seed in SEEDS:
            folder = BASE/f"train/{arm}_{seed}"
            meta = folder/"offline/provenance.json"
            ident = read(folder/"b290/provenance.json")["fingerprint"]["offline_sha256"]
            ensure(digest(meta) == ident, "offline training record")
            path = (folder/"offline/model_1000.d3").relative_to(ROOT).as_posix()
            yield (arm,seed,1000,0,path,read(meta)["models"]["1000"])
    yield from random_models()


def same_state(labels_a, labels_b, policy_a, policy_b):
    """Count exact switches, separating the teachers' preferred directions."""
    ensure(labels_a.shape == labels_b.shape == policy_a.shape == policy_b.shape, "unpaired choices")
    disagree = labels_a != labels_b
    copies = disagree & (policy_a == labels_a) & (policy_b == labels_b)
    opposite = disagree & (policy_a == labels_b) & (policy_b == labels_a)
    unchanged = disagree & (policy_a == policy_b)
    other = disagree & ~(copies | opposite | unchanged)
    return dict(n=len(labels_a), teacher_changes=int(disagree.sum()),
                both_follow=int(copies.sum()), reverse=int(opposite.sum()),
                students_same=int(unchanged.sum()), other_switch=int(other.sum()),
                different_despite_teacher_tie=int((~disagree & (policy_a != policy_b)).sum()))


def panel_data(selection):
    audit = read(PANEL/"audit.json")
    ensure(audit["protocol"] == digest(DATA/"protocol.json") and
           audit["input"] == digest(PANEL/"selection.json") and
           audit["script"] == digest(ROOT/"probe_prompt_states.py"), "unverified state probe")
    t = pd.read_csv(PANEL/"actions.csv",float_precision="round_trip")
    for key in ("episode","step","x","v"):
        np.testing.assert_array_equal(t[key],selection[key])
    ensure(t[["A","B"]].isin([0,1,2]).all().all(), "invalid action")
    return {a:t[a].to_numpy() for a in ARMS}


def holdout_scores(arm, spec, model, datasets, expected):
    for ref, splits in datasets.items():
        if arm not in ("random",ref):
            continue
        for split, d in splits.items():
            for when, obs in (("pre","observations"),("post","next_observations")):
                y = d["actions"]
                p = model.predict(d[obs]).reshape(-1)
                stats = score_labels(y,p)
                if split == "held_out" and when == "pre" and arm != "random" and spec["offline"] == 3000:
                    baseline = expected[arm, spec["seed"], spec["block"]]
                    for key in ("matches","true0_pred0","true2_pred2","states"):
                        ensure(int(baseline[key]) == stats[key], "disagreement with primary analysis")
                yield dict(**spec,reference=ref,split=split,input=when,**stats)


@torch.no_grad()
def probe(prepare=False):
    enforce_environment(ExperimentConfig(seed=SEEDS[0],device="cuda"))
    selection = pd.DataFrame(read(PANEL/"selection.json"))
    x = selection[["x","v"]].to_numpy(dtype=np.float32)
    left = x[:,1] < 0
    ensure((left.sum(), (x[:,1]>0).sum()) == (100,100), "unbalanced state panel")
    dest = OUT / "choices.csv"
    if not prepare:
        ensure(digest(dest) == read(OUT/"choices.json")["sha256"], "missing or modified frozen choices")
        labels = panel_data(selection)
        datasets = {a: {"train":load_group(a,0),"held_out":joined(a,(1,2))} for a in ARMS}
        verify = read(ANALYSIS/"verification.json")
        ensure(verify["episodes_held_out"] == 20 and
               digest(ANALYSIS/"actions.csv") == verify["files"]["actions.csv"], "primary actions")
        expected = {(r["arm"],int(r["seed"]),int(r["block"])):r for r in rows(ANALYSIS/"actions.csv")
                    if r["reference"] == r["arm"]}
    panel, decisions, metrics, by_group = [], {}, [], []
    for arm,seed,offline,block,path,sha in sources():
        model_file = ROOT / path
        ensure(digest(model_file) == sha and
               model_steps(initial_state(model_file)) == offline+max(0,200*block-258), "snapshot audit")
        model = load_pretrained_ddqn(model_file,DEVICE)
        ensure(model.impl.device == DEVICE, "wrong device")
        pred = model.predict(x).reshape(-1)
        spec = dict(arm=arm,seed=seed,offline=offline,block=block)
        choices = "".join(map(str,pred))
        ensure(len(choices) == len(x) and set(choices).issubset("012"), "illegal action")
        panel.append(dict(**spec, left_when_left=int((pred[left]==0).sum()),
                          right_when_right=int((pred[~left]==2).sum()), actions=choices,path=path,sha256=sha))
        if not prepare:
            metrics.extend(holdout_scores(arm,spec,model,datasets,expected))
            if arm in ARMS:
                decisions.setdefault((seed,offline,block),{})[arm] = pred
    ensure(len(panel) == len(SEEDS)*(3*len(BLOCKS)+2) == len(set(r["path"] for r in panel)), "model set")
    if dest.is_file():
        ensure(rows(dest) == [{k:str(v) for k,v in r.items()} for r in panel], "policy choice changed")
        meta = read(OUT/"choices.json")
        ensure(meta["sha256"] == digest(dest) and meta["selection"] == digest(PANEL/"selection.json"),
               "different panel")
    else:
        table(dest, panel)
        save(OUT/"choices.json",dict(selection=digest(PANEL/"selection.json"),sha256=digest(dest),
                                     script=digest(ROOT/"probe_prompt_transfer.py"),models=len(panel)))
    print("frozen choices",len(panel),"x",len(x))
    if prepare:
        return
    for (seed,offline,block), pair in decisions.items():
        for motion,mask in (("left",left),("right",~left),("all",np.ones(len(x),dtype=bool))):
            batch = same_state(labels["A"][mask],labels["B"][mask],pair["A"][mask],pair["B"][mask])
            by_group.append(dict(seed=seed,offline=offline,block=block,motion=motion,**batch))
    table(OUT/"changes.csv",by_group)
    table(OUT/"agreement.csv",metrics)
    save(OUT/"audit.json",dict(script=digest(ROOT/"probe_prompt_transfer.py"),states=len(x),
        policies=len(panel), files={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))},
        labels=digest(PANEL/"actions.csv"),primary=digest(ANALYSIS/"actions.csv")))
    print("teacher comparisons",len(metrics),"switch comparisons",len(by_group))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--prepare",action="store_true",help="freeze choices before reading the teacher panel")
    probe(args.parse_args().prepare)
