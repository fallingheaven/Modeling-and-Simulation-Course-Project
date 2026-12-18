"""Read-only audit of the A/B experiment using only the Python standard library.

With --deep, include locally retained model files, logs, and decoder caches.
Use collect_prompt_pair.py --verify to re-decode numeric tokens with the tokenizer.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"results/prompt_ab"
DATA = BASE/"collection"
WORK = ROOT/".runs/prompt_ab"
ANALYSIS = BASE/"analysis/b290"
ARMS = ("A","B")
SEEDS = tuple(range(42069,42074))


def require(test, where):
    if not test:
        raise ValueError(f"Audit failed: {where}")


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def hashes(folder, mapping):
    for name, expected in mapping.items():
        require(sha(folder/name) == expected, folder/name)


def progress():
    p = WORK/"progress.json"
    if p.exists():
        meta = load(p)
        print("Paired rollout group, step:",meta["group"],meta["step"])
    for p in sorted((BASE/"train").glob("*/b290/progress.json")):
        v = load(p)
        online = [float(r["reward"]) for r in rows(p.parent/"curve.csv") if r["phase"]=="online"]
        print(v["arm"],v["seed"],v["status"],v["completed"],"above floor",sum(x>-200 for x in online))


def collection(deep):
    protocol = load(DATA/"protocol.json")
    hashes(ROOT,protocol["source"])
    prompts = protocol["prompts"]
    hint = " "+protocol["hint"]
    require(prompts["B"].count(hint)==1 and prompts["B"].replace(hint,"")==prompts["A"], "prompt edit")
    auditor = load(BASE/"teachers/audit.json")
    require(auditor["groups"]==[0,1,2] and auditor["episodes"]==60 and
            auditor["protocol"] == sha(DATA/"protocol.json") and
            auditor["analysis"] == sha(ROOT/"analyze_prompt_data.py"),"teacher data")
    starts, files, sums = {}, [], {}
    for arm in ARMS:
        for g in range(3):
            key = f"{arm}{g}"
            files.append(sha(DATA/f"{key}.json"))
            meta = load(DATA/f"{key}.json")
            require(meta["arm"]==arm and meta["group"]==g and meta["protocol"]==auditor["protocol"],key)
            hashes(DATA,{key+".npz":meta["data_sha256"], key+"_steps.csv":meta["steps_sha256"],
                         key+"_calls.csv":meta["calls_sha256"]})
            steps = rows(DATA/f"{key}_steps.csv")
            calls = rows(DATA/f"{key}_calls.csv")
            require(len(steps)==sum(meta["lengths"])==sum(int(c["count"]) for c in calls),key)
            require([(int(r["episode"]),int(r["step"])) for r in steps] ==
                    [(g*10+i,t) for i,n in enumerate(meta["lengths"],1) for t in range(1,n+1)],key)
            for i,c in enumerate(calls,1):
                require(int(c["step"])==i,key)
                if deep:
                    hashes(WORK/"calls"/key, {f"{i:03}.npz": c["sha256"]})
            for r in steps:
                e,t = int(r["episode"]),int(r["step"])
                require(int(r["seed"])==42069+200*g+t-1 and r["arm"]==arm,key)
                if t==1:
                    require(starts.setdefault(e,r["x"])==r["x"],"mismatched reset")
                if g==0:
                    require(len(steps)==2000,"unequal training budget")
            sums.setdefault(arm,[]).extend(steps)
    require(files==auditor["collection"] and len(starts)==30 and
            sum(map(len,sums.values()))==auditor["actions"],"rollout set")
    for r in rows(BASE/"teachers/summary.csv"):
        group = sums[r["arm"]]
        if r["split"]!="all":
            group=[s for s in group if (int(s["episode"])<=10)==(r["split"]=="train")]
        counts = Counter(s["action"] for s in group)
        require([counts[str(i)] for i in range(3)]==[int(r[k]) for k in ("left","coast","right")] and
                sum(int(s["terminated"]) for s in group)==int(r["reached"]) and
                sum(float(s["v"])<0 and s["action"]=="0" for s in group)==int(r["left_when_left"]),
                "teacher summary")
    print("Teacher trajectories:",auditor["episodes"],"transitions:",auditor["actions"])


def runs(deep, require_holdout=True):
    checks=load(ANALYSIS/"verification.json")
    hashes(ANALYSIS,checks["files"])
    hashes(ROOT,checks["sources"])
    require((checks["episodes_held_out"]==20 or not require_holdout) and
            checks["runs"]==10 and checks["blocks"]==290
            and checks["snapshots"]==70 and not checks["matched"],"incomplete seed pairs")
    source = rows(ANALYSIS/"online.csv")
    indexed = {(r["arm"],int(r["seed"]),int(r["block"])):float(r["reward"]) for r in source}
    require(len(indexed)==len(source)==2900,"online records")
    fixed = rows(ANALYSIS/"fixed.csv")
    counts = Counter((r["arm"],int(r["seed"]),int(r["block"]),int(r["eval_seed"])) for r in fixed)
    require(len(counts)==len(fixed)==checks["test_episodes"]==3840,"fixed start matrix")
    goals = Counter((r["arm"],int(r["seed"]),int(r["block"])) for r in fixed if r["success"]=="True")
    means = {}
    for r in rows(ANALYSIS/"by_seed.csv"):
        a,s = r["arm"],int(r["seed"])
        root=BASE/f"train/{a}_{s}"
        path=root/"b290"
        stat=load(path/"progress.json")
        pre=load(root/"offline/provenance.json")
        hashes(path,{"curve.csv":stat["curve_sha256"]})
        require(stat["completed"]==290 and stat["status"]=="complete" and stat["grad_step"]==60742 and
                stat["online_seed"]==s+10000 and stat["target_update_interval"]==200 and
                pre["fingerprint"]["collection"]==sha(DATA/f"{a}0.npz") and
                pre["fingerprint"]["transition_format"]=="author_shift" and pre["updates"]==3000,
                path)
        if deep:
            hashes(root/"offline",{f"model_{k}.d3":v for k,v in pre["models"].items()})
            hashes(path,{"checkpoint.pkl":stat["checkpoint_sha256"],"models/b290.d3":stat["model_sha256"]})
        curve=rows(path/"curve.csv")
        require([p["phase"] for p in curve]==["prefix"]*10+["online"]*290,"prefix")
        vals=[float(v["reward"]) for v in curve[10:]]
        require(vals==[indexed[a,s,t] for t in range(1,291)] and
                sum(v>-200 for v in vals)==int(r["count_above_floor"]) and
                float(r["gain_above_floor"])==sum(vals)+58000 and
                math.isclose(sum(vals)/290,float(r["mean_return"])),"curve values")
        first=next((t for t in range(10,291) if sum(vals[t-10:t])>=-1700),None)
        require((first is None and r["hit_170"]=="") or (first and first==int(r["hit_170"])),"first hit")
        for b in (0,10,50,100,200,290):
            require(all(counts[a,s,b,z]==1 for z in range(100000,100064)),"missing fixed start")
            if b in (0,290):
                require(goals[a,s,b]==int(r[f"goals_b{b}"]),"fixed totals")
        means[a,s]=sum(vals)/290
    require(set(means)=={(a,s) for a in ARMS for s in SEEDS},"seed coverage")
    diffs=[means["B",s]-means["A",s] for s in SEEDS]
    main=next(r for r in rows(ANALYSIS/"paired.csv") if r["metric"]=="mean_return")
    require(all(math.isclose(v,float(main[f"delta_{s}"]),abs_tol=1e-12) for s,v in zip(SEEDS,diffs))
            and math.isclose(sum(diffs)/5,float(main["mean_diff"]),abs_tol=1e-12),"paired effects")
    if deep:
        for row in rows(ANALYSIS/"models.csv"):
            hashes(ROOT,{row["path"]:row["sha256"]})
    print("Online evaluations:",len(source),"fixed starts:",len(fixed),"mean B-A:",sum(diffs)/5)


def action_audit():
    counts={a:Counter(int(r["action"]) for g in (1,2) for r in rows(DATA/f"{a}{g}_steps.csv"))
            for a in ARMS}
    results=rows(ANALYSIS/"actions.csv")
    matrix={(r["arm"],r["reference"],int(r["seed"]),int(r["block"])) for r in results}
    require(len(results)==len(matrix)==140 and matrix=={
        (a,b,s,i) for a in ARMS for b in ARMS for s in SEEDS for i in (0,1,10,50,100,200,290)},
        "action comparisons")
    for row in results+rows(ANALYSIS/"teacher_controls.csv"):
        totals=counts[row["reference"]]
        n=sum(totals.values())
        hits=[int(row[f"true{i}_pred{i}"]) for i in range(3)]
        require(all(sum(int(row[f"true{i}_pred{j}"]) for j in range(3))==totals[i] for i in range(3)),
                "confusion matrix labels")
        require(sum(hits)==int(row["matches"]) and n==int(row["states"]),"confusion matrix trace")
        left,right=hits[0]/totals[0],hits[2]/totals[2]
        for k,v in (("agreement",sum(hits)/n),("left_recall",left),("right_recall",right),
                    ("balanced_lr",(left+right)/2)):
            require(math.isclose(float(row[k]),v,abs_tol=1e-12),k)
        if row.get("method")=="always_right":
            require(hits==[0,0,totals[2]],"always-right reference")
    print("Checked held-out confusion matrices:",len(results))


def additional(deep):
    for name,source in (("transfer","probe_prompt_transfer.py"),("costs","audit_prompt_budget.py"),
                        ("overlap","check_prompt_overlap.py"),
                        ("summary","summarize_prompt_checks.py")):
        meta = load(BASE/name/"audit.json")
        hashes(BASE/name,meta["files"])
        require(meta["script"]==sha(ROOT/source),source)
    summary=load(BASE/"summary/audit.json")
    require(summary["source"]==sha(ANALYSIS/"verification.json") and summary["held_out"]==20,
            "summary provenance")
    require(load(BASE/"overlap/audit.json")["primary"]==summary["source"],"overlap provenance")
    by_arm={r["arm"]:r for r in rows(BASE/"overlap/states.csv")}
    filtered=rows(BASE/"overlap/fresh.csv")
    require(len(filtered)==60,"overlap results")
    for row in filtered:
        sizes=by_arm[row["arm"]]
        require(int(sizes["same_raw"])==0 and int(sizes["same_text"])+int(row["states"])==4000 and
                int(sizes["new_left"])==sum(int(row[f"true0_pred{j}"]) for j in range(3)) and
                int(sizes["new_right"])==sum(int(row[f"true2_pred{j}"]) for j in range(3)),
                "filtered states")
    t=load(BASE/"transfer/audit.json")
    require(t["labels"]==sha(BASE/"state_probe/actions.csv") and t["primary"]==sha(ANALYSIS/"actions.csv")
            and t["policies"]==100 and t["states"]==200,"frozen transfer")
    states=rows(BASE/"state_probe/actions.csv")
    require(len(states)==200 and sum(float(p["v"])<0 for p in states)==100,"direction panel")
    frozen=load(BASE/"transfer/choices.json")
    require(frozen["selection"]==sha(BASE/"state_probe/selection.json") and
            frozen["sha256"]==sha(BASE/"transfer/choices.csv") and
            frozen["script"]==t["script"],"pre-recorded predictions")
    for r in rows(BASE/"transfer/choices.csv"):
        pred=r["actions"]
        require(len(pred)==200 and set(pred)<=set("012"),"prediction width")
        require(sum(s=="0" and float(z["v"])<0 for s,z in zip(pred,states))==int(r["left_when_left"])
                and sum(s=="2" and float(z["v"])>0 for s,z in zip(pred,states))==int(r["right_when_right"]),
                "student choices")
    for summary in rows(BASE/"state_probe/summary.csv"):
        motion = summary["motion"]
        subset=[p for p in states if (float(p["v"])<0)==(motion=="left")]
        act="0" if motion=="left" else "2"
        for arm in ARMS:
            require(sum(p[arm]==act for p in subset)==int(summary[arm+"_with_motion"]),"same-state counts")
        require(sum(p["A"]!=p["B"] for p in subset)==int(summary["changed_choice"]) and
                sum(p["A"]!=act and p["B"]==act for p in subset)==int(summary["changed_toward"]) and
                sum(p["A"]==act and p["B"]!=act for p in subset)==int(summary["changed_away"]),
                "same-state change")
    if deep:
        for r in rows(BASE/"costs/training.csv"):
            hashes(WORK,{f"train_{r['arm']}_{r['seed']}_290.log":r["log_sha256"]})
        for r in rows(BASE/"transfer/choices.csv"):
            hashes(ROOT,{r["path"]:r["sha256"]})
        for r in rows(BASE/"state_probe/calls.csv"):
            hashes(WORK/"calls"/f"{r['arm']}{20+int(r['batch'])}",{"001.npz":r["sha256"]})
    print("Frozen policies:",t["policies"],"direction-balanced states:",len(states))


def repeated_panel(deep):
    home=BASE/"state_probe"
    folder=home/"repeats"
    setup=load(folder/"protocol.json")
    report=load(folder/"audit.json")
    require(setup["script"]==sha(ROOT/"repeat_prompt_probe.py") and
            setup["first"]==sha(home/"actions.csv") and setup["selection"]==sha(home/"selection.json") and
            setup["protocol"]==sha(DATA/"protocol.json") and report["protocol"]==sha(folder/"protocol.json"),
            "sampling streams")
    hashes(folder,report["files"])
    streams=[rows(home/"actions.csv")]
    groups=set()
    for r in range(2,6):
        stream=rows(folder/f"r{r}_actions.csv")
        require(len(stream)==200 and all(
            all(row[k]==orig[k] for k in ("episode","step","x","v"))
            and int(row["seed"])==42069+200*(20*r+i//10)
            for i,(row,orig) in enumerate(zip(stream,streams[0]))),"mismatched replication states")
        streams.append(stream)
        for call in rows(folder/f"r{r}_calls.csv"):
            key=f"{call['arm']}{r*20+int(call['batch'])}"
            groups.add(key)
            if deep:
                hashes(WORK/"calls"/key,{"001.npz":call["sha256"]})
    require(len(groups)==160,"replication calls")
    for q in rows(folder/"summary.csv"):
        a,side=q["arm"],q["motion"]
        action="0" if side=="left" else "2"
        records=[[s[i][a] for s in streams] for i,p in enumerate(streams[0])
                 if (float(p["v"])<0)==(side=="left")]
        count=[x.count(action) for x in records]
        require(len(records)==100 and sum(count)==int(q["with_motion"])
                and sum(k>=3 for k in count)==int(q["majority"]),"repeated decisions")
        pairs=[(x[i],x[j]) for x in records for i in range(5) for j in range(5) if i!=j]
        given=[b for a0,b in pairs if a0==action]
        require(len(given)==int(q["conditional_pairs"]) and given.count(action)==int(q["repeat_pairs"])
                and math.isclose(sum(x==y for x,y in pairs)/len(pairs),float(q["same_action"]))
                and math.isclose(given.count(action)/len(given),float(q["repeat_if_with_motion"])),
                "repeatability score")
    print("Verified five sampling streams on the same 200 states.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep",action="store_true")
    p.add_argument("--progress",action="store_true")
    p.add_argument("--training-only",action="store_true",help="audit the completed training matrix on its own")
    p.add_argument("--repeats",action="store_true",help="also audit all five teacher sampling streams")
    options=p.parse_args()
    if options.progress:
        progress()
    elif options.training_only:
        runs(options.deep,require_holdout=False)
    else:
        collection(options.deep)
        runs(options.deep)
        action_audit()
        additional(options.deep)
        if options.repeats:
            repeated_panel(options.deep)
        print("Verified.")
