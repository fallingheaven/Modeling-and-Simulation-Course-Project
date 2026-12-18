"""Collect paired learning curves and independently check archived greedy rollouts.

Run only after replay_mechanism.py. --verify checks each byte of the derived tables.
No network, environment construction, fitting or optimizer step.
"""
import argparse
import csv
import gzip
import io
from statistics import mean

import numpy as np
import torch

from run_step5_boundary import initial_state

from improvement_data import ROOT, OUT, SEEDS
from mechanism_metrics import (check_physics, group_trials, groupby, observations,
                              paired_summary, summarize_trials)
from prompt_pair import digest, ensure, read, rows, save
from replay_mechanism import (MARKS, conditions, job, load_track, marks,
                              recorded, track_path)
from reset_adam import BASE, cases, paths, validate
from verify_improvements import measure

PARTS = ("keep", "reset", "head")
EFFECTS = ("first50", "first10", "avg", "last50", "early", "hit")
VERSION = 1


def table(path, data, verify):
    """CSV, UTF-8 BOM. Gzip's mtime is fixed for reproducibility."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    block = stream.getvalue().encode("utf-8-sig")
    if path.suffix == ".gz":
        stream = io.BytesIO()
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=6) as z:
            z.write(block)
        block = stream.getvalue()
    if verify:
        ensure(path.read_bytes()==block,"derived data changed "+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        temp = path.with_suffix(path.suffix+".tmp")
        temp.write_bytes(block)
        temp.replace(path)
    return {"rows":len(data), "sha256":digest(path)}


def cohorts(seed, arm):
    yield "first" if seed in SEEDS else "confirm"
    if arm.startswith("R"):
        yield "all"


def grouped(records, fields):
    expanded=[]
    for r in records:
        batches = list(cohorts(r["seed"], r["arm"]))
        if "head" in (r.get("kind"), r.get("variant"), r.get("control")):
            batches = batches[:1]
        expanded.extend(dict(batch=b,**r) for b in batches)
    yield from groupby(expanded, ("batch",*fields))


def old_curve(kind,arm,s):
    p, _, _ = recorded(kind,arm,s)
    curve = rows(p/"curve.csv")
    y = [float(r["reward"]) for r in curve if r["phase"]=="online"]
    ensure(len(y)==270 and all(v.is_integer() and -200<=v<=-1 for v in y),"parent length")
    prefix = 30 if kind=="keep" else 0
    ensure([r["phase"] for r in curve]==["prefix"]*prefix+["online"]*270 and
           all(float(r["reward"])==-100. for r in curve[:prefix]),"unexpected parent prefix")
    ensure(sum(y)-100*prefix==read(p/"progress.json")["score"],"parent score")
    return y,p



def verify_heads():
    """What was actually changed in the prior encoder-transfer intervention?"""
    results=[]
    for arm,s in conditions("head"):
        parent=paths(arm,s)[0]
        head=recorded("head",arm,s)[0]
        old,new=[initial_state(p/"models/b0.d3") for p in (parent,head)]
        original,other=[v["q_funcs"] for v in (old,new)]
        matrices=[k for k in original if "._encoder." in k]
        outputs=[k for k in original if "._fc." in k]
        ensure(len(matrices)==4 and len(outputs)==2 and set(original)==set(other),"network layout")
        ensure(all(torch.equal(original[k],other[k]) for k in matrices),"encoder changed")
        ensure(all(not torch.equal(original[k],other[k]) for k in outputs),"head not changed")
        ensure(not new["optim"]["state"] and len(old["optim"]["state"])==6,"head optimizer")
        distance=lambda z:max(float((t-z["targ_q_funcs"][k]).abs().max()) for k,t in z["q_funcs"].items())
        oldgap,newgap=distance(old),distance(new)
        meta=read(head/"provenance.json")
        ensure(newgap==0 and oldgap>0 and meta["start_step"]==0,"head synchronization")
        results.append(dict(arm=arm,seed=s,encoder_unchanged=True,head_changed=True,
                            old_target_max_gap=oldgap,new_target_max_gap=newgap,adam_step=0,
                            ddqn_clock=meta["start_step"],sync_interval=meta["config"]["target_update_interval"]))
    ensure(len(results)==15,"all prior heads")
    return results


def collect_curves():
    curves,summary,costs,sources = [],[],[],{}
    index={}
    for kind in PARTS:
        for arm,s in conditions(kind):
            key = dict(kind=kind,arm=arm,seed=s,online_seed=s+10000)
            if kind != "reset":
                y,p = old_curve(kind,arm,s)
            else:
                y = validate(arm,s,deep=True)
                p = paths(arm,s)[2]
                schedule, prov = read(p/"schedule.json"),read(p/"provenance.json")
                ref = index["keep",arm,s]
                ensure(y[0] == ref["block1"],"first score differs")
                ensure(schedule["events"]=={k:v for k,v in (
                    ("above_floor",measure(y)["first"]),("rolling_170",measure(y)["rolling170"])) if v is not None},
                       "event checkpoints")
                costs.append(dict(**key, interactions=200*len(y),updates=schedule["online_updates"],
                                  greedy_tests=len(y),offline_updates_added=0,seconds=schedule["seconds"],
                                  original_target_max_gap=prov["target_max_gap"],
                                  initial_sha=prov["fingerprint"]["initial_sha256"],
                                  reset_sha=prov["start_model_sha256"],
                                  n_models=len(schedule["models"])))
            sources[f"{kind}/{arm}_{s}"] = dict(curve=digest(p/"curve.csv"),folder=p.relative_to(ROOT).as_posix())
            metrics = measure(y)
            record = dict(**key,block1=y[0],first10=mean(y[:10]),first50=mean(y[:50]),
                          **metrics,hit=int(metrics["rolling170"] is not None))
            index[kind,arm,s] = record
            summary.append(record)
            curves.extend(dict(**key,block=j,reward=v) for j,v in enumerate(y,1))
    return curves,summary,costs,sources,index


def curve_groups(summary):
    groups=[]
    for key,rr in grouped(summary,("kind","arm")):
        hits = [r["rolling170"] for r in rr if r["hit"]]
        first = [r["first"] for r in rr if r["first"] is not None]
        ms = {k:mean(r[k] for r in rr) for k in ("first10","first50","avg","last50","last10","max10")}
        groups.append(dict(**key,n=len(rr),**ms,early=sum(r["early"] for r in rr),n_scores=len(rr)*270,
                      n_early_seeds=len(first),first_min=min(first,default=None),first_max=max(first,default=None),
                      n_hit=len(hits),hit_min=min(hits,default=None),hit_max=max(hits,default=None)))
    return groups


def paired_curves(idx):
    result=[]
    for batch,arm,s in cases():
        tests = [("reset","keep")]
        if ("head",arm,s) in idx:
            tests.extend([("head","keep"),("head","reset")])
        for variant,control in tests:
            x,y=idx[variant,arm,s],idx[control,arm,s]
            result.append(dict(variant=variant,control=control,arm=arm,seed=s,
                               **{k:x[k]-y[k] for k in EFFECTS},
                               variant_first=x["first"],control_first=y["first"],
                               variant_hit=x["rolling170"],control_hit=y["rolling170"]))
    effects = []
    for key,rr in grouped(result,("variant","control","arm")):
        for m in EFFECTS:
            effects.append(dict(**key,metric=m,**paired_summary([r[m] for r in rr])))
    return result,effects


def interactions(idx):
    """Objective gain within each teacher and the difference in gains, matched seeds only."""
    raw,group=[],[]
    for kind in PARTS[:2]:
        for loss in ("D","BC"):
            for s in SEEDS:
                for metric in ("first10","first50","avg","last50"):
                    def gain(a):
                        return idx[kind,a+loss,s][metric]-idx[kind,a,s][metric]
                    d7,d32=gain("M7"),gain("R")
                    raw.append(dict(kind=kind,loss=loss,seed=s,metric=metric,
                                    gain7=d7,gain32=d32,difference=d32-d7))
    for key,rr in groupby(raw,("kind","loss","metric")):
        group.append(dict(**key,gain7=mean(r["gain7"] for r in rr),gain32=mean(r["gain32"] for r in rr),
                          **paired_summary([r["difference"] for r in rr])))
    return raw,group


def episode_summary(kind,arm,s,b,arr):
    key = dict(kind=kind,arm=arm,seed=s,block=b,online_updates=max(0,b*200-258))
    trials = observations(arr)
    out = summarize_trials(trials)
    episodes = [dict(**key,**{k:v[i].item() for k,v in trials.items()}) for i in range(len(arr["steps"]))]
    both,won = trials["both"]==1, trials["success"]==1
    out["success_both"] = int((both & won).sum())
    out["success_without_both"] = int((~both & won).sum())
    out["success_late_switch"] = int((~both & won & (trials["both_episode"]==1)).sum())
    return dict(**key,**out),episodes


def collect_tracks():
    totals,episodes,diags = [],[],{}
    fullcheck,checks,index = {},{},{}
    for kind in PARTS:
        for arm,s in conditions(kind):
            job(kind,arm,s,verify=True)
            expected = {} if kind=="reset" else recorded(kind,arm,s)[1]
            for b in marks(kind,arm,s):
                path = track_path(kind,arm,s,b)
                t = load_track(path)
                if path not in fullcheck:
                    fullcheck[path] = check_physics(t)
                    name=path.relative_to(BASE).as_posix()
                    diags[name]=dict(hash=digest(path),tag=digest(path.with_suffix(".json")),
                                     n_steps=fullcheck[path],original=b in expected)
                    if b in expected:
                        checks[name]=len(expected[b])
                else:
                    ensure(kind=="reset" and b==0, "unexpected alias")
                record,eps = episode_summary(kind,arm,s,b,t)
                totals.append(record)
                episodes.extend(eps)
                index[kind,arm,s,b] = (record,np.asarray(t["success"]))
    stats = dict(unique=len(diags),total=len(totals),aliased=len(totals)-len(diags),
                 unique_rollouts=64*len(diags),transitions=sum(fullcheck.values()),
                 original_rollouts=sum(checks.values()))
    return totals,episodes,index,stats,diags


def group_fixed(records):
    grouped_records=[]
    for key,rr in grouped(records,("kind","arm","block")):
        counts = {col:sum(r[col] for r in rr) for col in ("success_both","success_without_both","success_late_switch")}
        grouped_records.append(dict(**key,online_updates=rr[0]["online_updates"],**group_trials(rr),**counts))
    return grouped_records


def fixed_effects(index):
    pairs=[]
    for batch,arm,s in cases():
        for variant,control in [("reset","keep"),("head","keep"),("head","reset")]:
            for b in MARKS:
                if (variant,arm,s,b) not in index or (control,arm,s,b) not in index:
                    continue
                x,xt = index[variant,arm,s,b]
                y,yt = index[control,arm,s,b]
                pairs.append(dict(variant=variant,control=control,arm=arm,seed=s,block=b,
                                  changed_to_goal=int(np.count_nonzero(xt & ~yt)),
                                  lost_goal=int(np.count_nonzero(~xt & yt)),
                                  **{k:x[k]-y[k] for k in ("success","both","gain","vmax","push_switch")}))
    agg = []
    for key,rr in grouped(pairs,("variant","control","arm","block")):
        changes = {col:sum(r[col] for r in rr) for col in ("changed_to_goal","lost_goal")}
        diffs = [r["success"] for r in rr]
        ensure(sum(diffs)==changes["changed_to_goal"]-changes["lost_goal"],"fixed pair")
        agg.append(dict(**key,**changes,**paired_summary(diffs)))
    return pairs,agg


def transition_summary(index):
    trans=[]
    for kind in PARTS:
        for arm,s in conditions(kind):
            snapshots = marks(kind,arm,s)
            moments = list(zip(snapshots[:-1],snapshots[1:]))
            moments += [(0,5),(0,10),(10,50),(50,270)]
            for b,c in dict.fromkeys(moments):
                if b not in snapshots or c not in snapshots:
                    continue
                _,a = index[kind,arm,s,b]
                _,z = index[kind,arm,s,c]
                trans.append(dict(kind=kind,arm=arm,seed=s,before=b,after=c,
                                  kept_goal=int(np.sum(a & z)),lost_goal=int(np.sum(a & ~z)),
                                  gained_goal=int(np.sum(~a & z)),never_goal=int(np.sum(~a & ~z))))
    agg=[]
    for key,rr in grouped(trans,("kind","arm","before","after")):
        counts = {k:sum(r[k] for r in rr) for k in ("kept_goal","lost_goal","gained_goal","never_goal")}
        ensure(sum(counts.values())==len(rr)*64,"two-snapshot cross tab")
        agg.append(dict(**key,n=len(rr),**counts))
    return trans,agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    ensure(len(list(cases()))==45,"design")
    curves,summary,cost,sources,idx = collect_curves()
    ensure(len(curves)==105*270 and len(summary)==len(sources)==105 and len(cost)==45,"curve count")
    pairs,delta = paired_curves(idx)
    interaction,means = interactions(idx)
    groups = curve_groups(summary)
    fixed,eps,traces,stats,tags = collect_tracks()
    ensure(stats["unique"]==911 and stats["aliased"]==45 and len(eps)==956*64 and
           stats["original_rollouts"]==376*64,"unexpected replay count")
    for batch,arm,s in cases():
        ensure(traces["reset",arm,s,0][0]["success"]==traces["keep",arm,s,0][0]["success"],"alias")
    matched,matchgroups = fixed_effects(traces)
    trans,transgroups = transition_summary(traces)
    fixed_groups=group_fixed(fixed)
    tables={"online/curves.csv":curves,"online/by_seed.csv":summary,"online/groups.csv":groups,
            "online/pairs.csv":pairs,"online/effects.csv":delta,"online/interaction_by_seed.csv":interaction,
            "online/interaction.csv":means,"online/costs.csv":cost,"online/head_audit.csv":verify_heads(),
            "fixed/by_seed.csv":fixed,"fixed/groups.csv":fixed_groups,"fixed/episodes.csv.gz":eps,
            "fixed/pairs.csv":matched,"fixed/effects.csv":matchgroups,"fixed/transitions_by_seed.csv":trans,
            "fixed/transitions.csv":transgroups}
    files={k:table(BASE/k,v,args.verify) for k,v in tables.items()}
    audit = dict(version=VERSION,complete=True,reference_curves=45,reference_heads=15,new_curves=len(cost),
                 interactions=sum(r["interactions"] for r in cost),updates=sum(r["updates"] for r in cost),
                 offline_updates_added=0,seconds=sum(r["seconds"] for r in cost),**stats,
                 design=digest(BASE/"design.zh-CN.md"),registry=digest(OUT/"comparison/audit.json"),
                 scripts={f:digest(ROOT/f) for f in ["mechanism_metrics.py","summarize_mechanism.py",
                     "replay_mechanism.py","reset_adam.py","launch_adam.py","verify_improvements.py"]},
                 tables=files,sources=sources,tracks=tags)
    if args.verify:
        ensure(audit==read(BASE/"audit.json"),"inconsistent audit manifest")
    else:
        save(BASE/"audit.json",audit)
    print("VERIFIED" if args.verify else "WROTE",len(files),len(cost),stats)
    for r in delta:
        if r["arm"]=="RBC" and r["metric"]=="first50" and r["variant"]=="reset":
            print("PRIMARY",r)


if __name__=="__main__":
    main()
