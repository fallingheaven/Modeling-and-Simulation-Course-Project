"""Read-only checks for the 14B experiment. Use --progress while it runs."""
import argparse
from datetime import datetime
import re
import time

import numpy as np
import pandas as pd

from prompt_pair import (GENERATION, PROMPTS, ROOT, SEEDS, digest, ensure, read, rows)
from teacher14_common import (A_BASE, A_DATA, A_PROTOCOL, BASE, BLOCKS, CACHE, DATA, LABELS,
                              LONG, PANEL, REFERENCE, SELECTION, series, source, trained)


def progress():
    for name in ("load","progress","panel_progress"):
        path = CACHE/f"{name}.json"
        if not path.exists():
            continue
        d = read(path)
        if name=="load":
            print(d["device"],"load",round(d["seconds"],1),"s, footprint",round(d["model_bytes"]/2**30,2),"GiB")
        else:
            print(name,d,"age",round(time.time()-path.stat().st_mtime),"s")
    for group in range(3):
        d=DATA/f"C{group}.json"
        if d.exists():
            rec=read(d)
            print(f"C{group}",sum(rec["lengths"]),"steps",rec["successes"],"goals",rec["actions"])
    generated = sorted((CACHE/"calls").glob("C*/*.npz"))
    if generated:
        ts = np.sort([p.stat().st_mtime for p in generated])
        cost = np.diff(ts)[-20:]
        count_left = sum(max(0,200-max([int(f.stem) for f in generated if f.parent.name==f"C{i}"] or [0]))
                         for i in range(3) if not (DATA/f"C{i}.json").exists())
        count_left += 100-sum(int(f.parent.name[1:])>=20 for f in generated)
        print(datetime.fromtimestamp(ts[-1]).isoformat(timespec="seconds"),len(ts),"cached batches")
        if len(cost):
            avg = cost.mean()
            print("last",len(cost),"mean",round(avg,2),"s",
                  "remaining at most",count_left,"batches",round(avg*count_left/3600,2),"h at this pace")
    # Reading a replaceable destination can briefly block its rename on Windows.
    # Worker logs are append-only, including when resuming a partial run.
    for log in sorted(CACHE.glob("*_*.log")):
        arm,seed,total = log.stem.split("_")
        lines = log.read_text(encoding="utf-8",errors="replace").splitlines()
        markers = [line for line in lines if re.match(r"^(C|A|Aeq) 42\d{3} ",line)]
        starts = sum("Parameters " in x and "params=" in x for x in lines)
        print(log.stem,"started blocks",max(starts+(290 if total=="1000" else -1),0),
              "last mark",markers[-1] if markers else "none",
              "last line",lines[-1][:65] if lines and "Error:" in lines[-1] else "")


def check_files(folder,meta):
    for name,sha in meta["files"].items():
        ensure(digest(folder/name)==sha,f"modified {folder.name}/{name}")
    for name,sha in meta.get("sources",{}).items():
        ensure(digest(ROOT/name)==sha,"modified "+name)


def check_protocol():
    cfg = read(DATA/"protocol.json")
    a = read(A_DATA/"protocol.json")
    ensure(cfg["model"]=="Qwen/Qwen2.5-14B-Instruct" and cfg["baseline"]==digest(A_DATA/"protocol.json")==A_PROTOCOL
           and cfg["prompt"]==a["prompts"]["A"]==PROMPTS["A"] and cfg["generation"]==GENERATION
           and cfg["selection"]==SELECTION==digest(REFERENCE/"selection.json"),"wrong protocol")
    for key in set(cfg).intersection(a)-{"model","weights","source"}:
        ensure(cfg[key]==a[key],"unpaired "+key)
    for name,sha in cfg["source"].items():
        ensure(digest(ROOT/name)==sha,"inference code "+name)
    for name in ("tokenizer.json","tokenizer_config.json","merges.txt","vocab.json"):
        ensure(cfg["weights"][name]["Sha256"]==a["weights"][name]["Sha256"],"tokenizer file")
    return cfg


def check_collection(deep):
    check_protocol()
    teacher = BASE/"teachers"
    audit = read(teacher/"audit.json")
    check_files(teacher,audit)
    ensure(audit["groups"]==3 and audit["protocol"]==digest(DATA/"protocol.json"),"partial summaries")
    eps = pd.read_csv(teacher/"episodes.csv",float_precision="round_trip")
    totals = pd.read_csv(teacher/"summary.csv")
    n = count = 0
    for a in LABELS:
        info = eps[eps.arm==a]
        np.testing.assert_array_equal(info.episode,range(1,31))
        for g in range(3):
            d = series(a,g)
            name = f"{a}{g}"
            path = source(a)
            meta = read(path/f"{name}.json")
            ensure(digest(path/f"{name}.json")==audit["inputs"][name],"summary sources")
            part = info.iloc[10*g:10*g+10]
            np.testing.assert_array_equal(part.steps,meta["lengths"])
            np.testing.assert_array_equal(part[["left","coast","right"]].sum(),np.bincount(d["actions"],minlength=3))
            ensure(part.reached.sum()==d["terminated"].sum() and part.reward.sum()==-len(d["actions"]),"episodes")
            trace = pd.read_csv(path/f"{name}_steps.csv",float_precision="round_trip")
            calls = rows(path/f"{name}_calls.csv")
            np.testing.assert_array_equal(trace.action,d["actions"])
            np.testing.assert_array_equal(trace.seed,42069+200*g+trace.step-1)
            ensure(len(calls)==max(meta["lengths"]) and sum(int(z["count"]) for z in calls)==len(trace),
                   "batch accounting")
            n+=len(trace)
            if deep and a=="C":
                for step,row in enumerate(calls,1):
                    ensure(int(row["step"])==step and digest(CACHE/f"calls/{name}/{step:03}.npz")==row["sha256"],
                           "rollout decode cache")
                    count+=1
        overall = totals[(totals.arm==a)&(totals.split=="all")].iloc[0]
        ensure(overall.reached==info.reached.sum() and overall.steps==info.steps.sum() and
               np.isclose(overall.left_if_left,info.left_when_left.sum()/info.moving_left.sum()),"pooled rates")
    ensure(n==audit["transitions"] and len(eps)==60,"teacher totals")
    np.testing.assert_array_equal(eps[eps.arm=="A"].x0,eps[eps.arm=="C"].x0)
    lookup = pd.read_csv(teacher/"lookup_episodes.csv")
    for q in rows(teacher/"lookup.csv"):
        found = lookup[(lookup.arm==q["arm"])&(lookup["keys"]==q["keys"])]
        np.testing.assert_array_equal(found.seed,np.arange(940000,940320))
        ensure(len(found)==320 and found.reached.sum()==int(q["reached"]) and
               np.isclose(found.steps.mean(),float(q["mean_steps"])),"lookup result")
    print("Replayed",len(eps),"episodes with",n,"steps and checked",len(lookup),"lookup outcomes.")
    return count


def check_panel(deep):
    audit = read(PANEL/"audit.json")
    check_files(PANEL,audit)
    ensure(audit["selection"]==SELECTION and audit["source"]==digest(ROOT/"analyze_teacher14.py")
           and audit["protocol"]==digest(DATA/"protocol.json"),"panel provenance")
    vote = pd.read_csv(PANEL/"votes.csv",float_precision="round_trip")
    records = []
    for i in range(1,6):
        ans = pd.read_csv(PANEL/f"r{i}_actions.csv",float_precision="round_trip")
        prior = pd.read_csv(REFERENCE/("actions.csv" if i==1 else f"repeats/r{i}_actions.csv"),
                            float_precision="round_trip")
        for field in ("x","v","episode","step","seed","A"):
            np.testing.assert_array_equal(ans[field],prior[field])
        np.testing.assert_array_equal(ans.seed,42069+200*np.repeat(np.arange(20*i,20*i+20),10))
        ensure(len(ans)==200 and ans.C.isin([0,1,2]).all(),"invalid panel")
        records.append(ans)
        if deep:
            for j,row in enumerate(rows(PANEL/f"r{i}_calls.csv")):
                ensure(row["sha256"]==digest(CACHE/f"calls/C{20*i+j}/001.npz"),"panel decode cache")
    for r in rows(PANEL/"summary.csv"):
        arm = r["arm"]
        side = 0 if r["motion"]=="left" else 2
        flag = vote.v<0 if side==0 else vote.v>0
        y = np.stack([q[arm].to_numpy() for q in records])
        for action in range(3):
            np.testing.assert_array_equal(vote[f"{arm}_vote{action}"],(y==action).sum(0))
        hits = (y[:,flag]==side).sum(0)
        ensure(len(hits)==100 and int(r["with_motion"])==hits.sum() and
               int(r["majority"])==(hits>=3).sum() and int(r["repeat_pairs"])==(hits*(hits-1)).sum()
               and int(r["conditional_pairs"])==4*hits.sum(),"panel rate")
    print("Paired panel validated, 200 states x 5 streams per teacher.")


def check_training(end,deep):
    site = BASE/f"analysis/b{end}"
    meta = read(site/"verification.json")
    check_files(site,meta)
    expected = ["A","C"]+(["Aeq"] if end==290 and sum(read(DATA/"C0.json")["lengths"])<2000 else [])
    ensure(meta["blocks"]==end and set(meta["counts"])==set(expected),"model roster")
    values = pd.read_csv(site/"online.csv")
    summary = pd.read_csv(site/"by_seed.csv")
    fixed = pd.read_csv(site/"fixed.csv")
    features = pd.read_csv(site/"features.csv")
    crossing = pd.read_csv(site/"first_crossings.csv")
    blocks = BLOCKS+(LONG if end==1000 else ())
    models = pd.read_csv(site/"models.csv")
    n = len(expected)*len(SEEDS)
    ensure(len(values)==n*end and len(models)==len(features)==len(blocks)*n and
           len(fixed)==(len(blocks)-1)*n*64 and len(summary)==n,"incomplete results")
    ensure(fixed.groupby("eval_seed").start.nunique().max()==1 and
           ((fixed.reward==-200)|fixed.success).all() and not fixed.block.eq(1).any(),"fixed resets")
    np.testing.assert_array_equal(fixed.left+fixed.coast+fixed.right,-fixed.reward)
    for _,group in fixed.groupby(["arm","seed","block"]):
        np.testing.assert_array_equal(group.eval_seed,range(100000,100064))
    events = 0
    for arm in expected:
        for seed in SEEDS:
            folder = trained(arm,seed,f"b{end}")
            check = read(folder/"progress.json")
            ensure(check["completed"]==end and check["status"]=="complete" and
                   check["online_seed"]==seed+10000 and check["grad_step"]==3000+end*200-258 and
                   check["curve_sha256"]==digest(folder/"curve.csv"),"progress")
            curve = pd.read_csv(folder/"curve.csv")
            ensure(curve.phase.tolist()==["prefix"]*10+["online"]*end,"phases")
            def sub(frame):
                return frame[(frame.arm==arm)&(frame.seed==seed)]
            reward = sub(values).reward.to_numpy()
            np.testing.assert_array_equal(sub(values).block,np.arange(1,end+1))
            np.testing.assert_array_equal(reward,curve.reward.iloc[10:])
            info = sub(summary).iloc[0]
            rolls = np.convolve(reward,np.ones(10)/10,"valid")
            hits = np.flatnonzero(np.convolve(reward,np.ones(10),"valid")>=-1700)
            above = np.flatnonzero(reward>-200)
            ensure(np.isclose(info.mean_return,reward.mean()) and np.isclose(info.best10,rolls.max()) and
                   info.gain_above_floor==(reward+200).sum() and info.count_above_floor==len(above) and
                   (info.hit_170==hits[0]+10 if len(hits) else pd.isna(info.hit_170)) and
                   (info.first_above_floor==above[0]+1 if len(above) else pd.isna(info.first_above_floor)),
                   "online indicators")
            starts = sub(fixed)
            for b in (0,end):
                ensure(info[f"goals_b{b}"]==starts[starts.block==b].success.sum(),"goal count")
            marks = set()
            if len(hits):
                marks.add(int(hits[0]+10))
            if len(above):
                marks.add(int(above[0]+1))
            cross = sub(crossing)
            ensure(set(cross.block)==marks and len(cross)==len(marks)*64,"first-event roster")
            events+=len(marks)
            for b in marks:
                test = cross[cross.block==b]
                np.testing.assert_array_equal(test.eval_seed,np.arange(100000,100064))
                ensure(test.online_reward.eq(reward[b-1]).all(),"event returns")
                if deep:
                    ensure(test.sha256.eq(digest(folder/f"models/b{b}.d3")).all(),"event weights")
            if deep:
                from evaluate_teacher14 import audit
                np.testing.assert_array_equal(audit(arm,seed,end),reward)
                if (folder/"resume_b10.json").is_file():
                    info=read(folder/"resume_b10.json")
                    archive=CACHE/"resume_b10"
                    for name,sha in info["files"].items():
                        ensure(digest(archive/name)==sha,"recovery archive "+name)
                    ensure(info["resume_from_block"]==11 and info["buffer_count"]==1990 and
                           digest(archive/f"{arm}_{seed}_{end}.log")==info["log_before_resume"] and
                           digest(folder/"models/b10.d3")==info["files"]["models/b10.d3"],"b10 recovery")
                    np.testing.assert_array_equal(pd.read_csv(archive/"curve.csv").reward,curve.reward[:20])
    if deep:
        for m in models.itertuples():
            ensure(digest(ROOT/m.path)==m.sha256,"model "+m.path)
    for rec in rows(site/"paired.csv"):
        means = summary.pivot(index="seed",columns="arm",values=rec["metric"])
        diff = means["C"]-means[rec["control"]]
        np.testing.assert_allclose(diff.to_numpy(),[float(rec[f"delta_{s}"]) for s in SEEDS],atol=1e-10)
        ensure(np.isclose(diff.mean(),float(rec["mean_diff"])) and
               np.isclose(diff.std(ddof=1),float(rec["sd_diff"])),"paired contrast")
    print("b",end,"runs",n,"online",len(values),"fixed",len(fixed),"event snapshots",events)
    return bool((values[values.arm.isin(LABELS)].reward==-200).all())


def check_transfer(total,deep):
    folder = BASE/"transfer"
    manifest = read(folder/"audit.json")
    check_files(folder,manifest)
    ensure(manifest["total"]==total and manifest["selection"]==SELECTION and
           manifest["labels"]==digest(PANEL/"votes.csv"),"transfer labels")
    matrix = pd.read_csv(folder/"agreement.csv")
    choices = rows(folder/"choices.csv")
    ensure(len(choices)==manifest["policies"] and len(matrix)==10*len(choices),"student comparisons")
    conf = matrix[[f"true{i}_pred{j}" for i in range(3) for j in range(3)]].to_numpy().reshape(-1,3,3)
    np.testing.assert_array_equal(conf.sum(axis=(1,2)),matrix.states)
    np.testing.assert_array_equal(conf.trace(axis1=1,axis2=2),matrix.matches)
    np.testing.assert_allclose(matrix.matches/matrix.states,matrix.agreement)
    for direction,i in [("left",0),("right",2)]:
        denom = conf[:,i,:].sum(1)
        use = denom>0
        np.testing.assert_allclose(conf[use,i,i]/denom[use],matrix.loc[use,direction+"_recall"])
    left = np.array([row["v"]<0 for row in read(REFERENCE/"selection.json")])
    for c in choices:
        p = np.array(list(c["actions"]),int)
        ensure(len(p)==200 and int(c["left_when_left"])==(p[left]==0).sum()
               and int(c["right_when_right"])==(p[~left]==2).sum(),"policy choices")
        if deep:
            ensure(digest(ROOT/c["path"])==c["sha256"],"transfer policy")
    budget = BASE/"costs"
    costs = read(budget/"audit.json")
    check_files(budget,costs)
    ensure(costs["total"]==total and costs["script"]==digest(ROOT/"audit_teacher14_budget.py"),"budget")
    if deep:
        for rec in rows(budget/"training.csv"):
            if int(rec["previously_archived"])==0:
                desc = f"{rec['arm']}_{rec['seed']}_{rec['to_block']}"
                ensure(digest(CACHE/f"{desc}.log")==rec["log_sha256"],"training log")
    print("Student decision checks",len(choices),"policies,",len(matrix),"confusion matrices.")


def supplemental(deep):
    site = BASE/"first_success"
    events = read(site/"audit.json")
    check_files(site,events)
    main = BASE/"analysis/b290"
    ensure(events["events"]==digest(main/"first_crossings.csv") and
           events["snapshots"]==digest(main/"models.csv") and
           events["panel"]==digest(PANEL/"votes.csv"),"event metadata")
    fixed = pd.read_csv(main/"fixed.csv")
    first = pd.read_csv(main/"first_crossings.csv")
    control = pd.read_csv(site/"episodes.csv")
    panel = pd.read_csv(site/"choices.csv")
    sums = pd.read_csv(site/"summary.csv")
    ensure(sums.block.tolist()==events["blocks"] and len(control)==320*len(sums) and
           control.groupby("eval_seed").start.nunique().max()==1,"extra test rows")
    np.testing.assert_array_equal(control.left+control.coast+control.right,-control.reward)
    for item in sums.itertuples():
        test = control[control.block==item.block]
        np.testing.assert_array_equal(test.eval_seed,np.arange(940000,940320))
        ref = first if item.selected else fixed[(fixed.arm==item.arm)&(fixed.seed==item.seed)&(fixed.block==item.block)]
        responses = panel[panel.block==item.block]
        ensure(len(ref)==64 and item.goals64==ref.success.sum() and item.goals320==test.success.sum() and
               np.isclose(test.reward.mean(),item.reward320) and np.isclose(ref.reward.mean(),item.reward64) and
               np.isclose(item.agreement,item.matches/item.states) and len(responses)==200 and
               item.left_panel==((responses.v<0)&(responses.action==0)).sum() and
               item.right_panel==((responses.v>0)&(responses.action==2)).sum(),"event test")
        if deep:
            from teacher14_common import weights
            ensure(digest(weights(item.arm,item.seed,item.block))==item.sha256,"event model")
    extra=BASE/"diagnostics"
    diag=read(extra/"audit.json")
    check_files(extra,diag)
    ensure(diag["event"]==digest(site/"audit.json") and diag["main"]==digest(main/"features.csv")
           and diag["test"]==5120 and diag["bank"]==digest(ROOT/"results/step5_gpu251/features/bank.csv")
           and diag["untrained"]==digest(ROOT/"results/step5_gpu251/features/core/probe_by_seed.csv"),
           "diagnostic sources")
    offline=pd.read_csv(extra/"offline.csv")
    ensure(len(offline)==25 and all(sorted(g.seed)==list(SEEDS) for _,g in offline.groupby(["arm","updates"])),
           "probe seeds")
    import gymnasium as gym
    env=gym.make("MountainCar-v0")
    try:
        for b,df in pd.read_csv(extra/"example.csv",float_precision="round_trip").groupby("block"):
            obs,_=env.reset(seed=diag["example"])
            for r in df.itertuples():
                np.testing.assert_array_equal(obs,[r.x,r.v])
                obs,_,done,cut,_=env.step(int(r.action))
                np.testing.assert_array_equal(obs,[r.x_next,r.v_next])
                ensure(r.goal==int(done) and (done or cut)==(r.step==len(df)),"illustrated route")
            entry=control[(control.block==b)&(control.eval_seed==diag["example"])].iloc[0]
            ensure(len(df)==-entry.reward and entry.success==done,"example outcomes")
    finally:
        env.close()
    plots=read(BASE/"plots.json")
    check_files(BASE,plots)
    ensure(plots["script"]==digest(ROOT/"plot_teacher14.py"),"plot script")
    print("Confirmed",len(control),"additional rollouts, four illustrated routes and",len(offline),"readouts.")


def verify(deep):
    n = check_collection(deep)
    check_panel(deep)
    if deep:
        print("Verified",n+100,"new generation cache files.")
    extra = check_training(290,deep)
    if extra:
        check_training(1000,deep)
    ensure(extra==(BASE/"analysis/b1000/verification.json").exists(),"extension criterion")
    check_transfer(1000 if extra else 290,deep)
    if not extra:
        supplemental(deep)
    print("C14 checks passed.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--progress",action="store_true")
    p.add_argument("--deep",action="store_true",help="on original host, check caches, logs, GPU environment and models")
    args = p.parse_args()
    if args.progress:
        progress()
    else:
        verify(args.deep)
