"""Experiment inventory and validation. Requires only Python's standard library.

--progress reports expected jobs without loading any saved model. The default
checks runner and curve digests. --deep checks local model/checkpoint files too.
--write explicitly publishes the complete inventory after all checks have passed.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT/"results"
S5,S6,S7 = [R/f"step{n}_gpu251" for n in (5,6,7)]
SEEDS = range(42069,42074)
ARMS = ("llm","random","policy")
VERSIONS = {"torch":"2.5.1+cu121","d3rlpy":"2.6.1","gymnasium":"0.29.1","numpy":"2.2.6"}


def expected():
    for seed in SEEDS:
        for arm in ARMS:
            for k in (range(2,6) if seed==42069 else [2]):
                for mode in ("reset","carry"):
                    n = 5990 if seed==42069 and mode=="carry" else 290
                    p = S5/"boundaries"/f"{arm}_{seed}"/f"r{k}_{mode}"
                    yield "boundaries",p,arm,seed,k,mode,n,"run_step5_boundary.py"
        for arm in (*ARMS,"online","mix","split","retain"):
            series = [(k,"main") for k in range(1,6)] + ([(2,"reset")] if arm in ARMS else [])
            for k,mode in series:
                p = S5/"short"/f"{arm}_{seed}"/f"r{k}_{mode}"
                yield "short",p,arm,seed,k,mode,300 if arm=="online" else 290,"run_step5_short.py"
        for arm in ("online200","mix200","freeze_untrained",
                    *(f"{op}_{s}" for op in ("freeze","tune") for s in ARMS)):
            n = 5990 if arm.endswith("200") else 1000
            yield "controls",S5/"controls"/f"{arm}_{seed}",arm,seed,0,"",n,"run_step5_controls.py"
        for arm in ("mix_random","mix_policy"):
            yield "mix_sources",S5/"mix_sources"/f"{arm}_{seed}",arm,seed,0,"",1000,"run_step5_mix_sources.py"
        for arm in ("mix_permuted","mix_right"):
            yield "mix_actions",S5/"mix_actions"/f"{arm}_{seed}",arm,seed,0,"",1000,"run_step5_actions.py"
        for size in ("7b","32b","7bcut","random"):
            for n in ([10] if size=="7bcut" else [10,20] if size=="random" else [10,20,30]):
                for t in ([1000] if size=="random" else [1000,3000]):
                    if (size,n,t)==("7b",10,3000):
                        continue
                    arm = f"{size}_{n}_{t}"
                    if seed==42069 and size!="random":
                        group,dir_,runner = "matrix",S6/"local"/arm,"run_step6_matrix.py"
                    elif size=="random" or (size=="7b" and n<=20):
                        group,dir_,runner = "confirmation",S7/"local"/f"{arm}_{seed}","run_step7_confirmation.py"
                    else:
                        continue
                    for k in range(1,6):
                        yield group,dir_/f"r{k}_main",arm,seed,k,"main",300-n,runner


def digest(p):
    result = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(cond,label):
    if not cond:
        raise ValueError(label)


def snapshots(job):
    """The runners save different sets of diagnostic time points."""
    group,path,_,_,_,_,last,_ = job
    steps = {1,10,50,100,200,last}
    if group != "boundaries":
        steps.add(0)
    if group in ("matrix","confirmation"):
        steps.add(270)
    else:
        steps.add(290)
    if group in ("controls","mix_sources","mix_actions"):
        steps.add(300)
    if last >= 1000:
        steps.update([500,1000])
    if last > 1000:
        steps.add(2500)
    for block in sorted(steps):
        yield path/f"models/b{block}.d3"


def weights_inventory(jobs, rows):
    paths=[]
    for job,rec in zip(jobs,rows,strict=True):
        for p in snapshots(job):
            h=digest(p)
            if p.name=="b0.d3":
                check(h==rec["initial_model_sha256"],str(p))
            if p.name==f"b{job[6]}.d3":
                check(h==rec["model_sha256"],str(p))
            paths.append(dict(group=job[0],path=p.relative_to(ROOT).as_posix(),sha256=h))
    check(len(paths)==len({p["path"] for p in paths})==3741,"snapshot count")
    links={p["path"]:p["sha256"] for p in paths}
    for name,n in (("core",240),("early",135)):
        with (S5/f"features/{name}/models.csv").open(encoding="utf-8",newline="") as stream:
            models=[m for m in csv.DictReader(stream) if m["path"]]
        check(len(models)==n,"probe archive count")
        for m in models:
            ref=ROOT/m["path"]
            check(ref.resolve().is_relative_to(ROOT),"probe path")
            actual=links[m["path"]] if name=="early" else digest(ref)
            check(actual==m["model_sha256"],str(ref))
    for name,n in (("transfer",200),("mix",240)):
        with (S5/f"features/{name}/by_seed.csv").open(encoding="utf-8",newline="") as stream:
            probes=list(csv.DictReader(stream))
        check(len(probes)==n,"transfer or mix probe count")
        for rec in probes:
            arm,seed,b=rec["arm"],rec["seed"],rec["block"]
            group=("mix_sources" if arm in ("mix_random","mix_policy") else
                   "mix_actions" if arm in ("mix_permuted","mix_right") else "controls")
            path=S5/group/f"{arm}_{seed}"/f"models/b{b}.d3"
            check(links[path.relative_to(ROOT).as_posix()]==rec["model_sha256"],str(path))
    return paths


def analysis_inventory(deep):
    """Index the results used for the report. Do not count them as new training."""
    s4=R/"comparisons/step4_gpu251_5seed"
    archived=read(s4/"sources.json")
    check(len(archived)==25,"Step 4 run count")
    for item in archived.values():
        path=ROOT/item["directory"]
        check(path.resolve().is_relative_to(ROOT),"Step 4 path")
        check(digest(path/"metadata.json")==item["metadata_sha256"] and
              digest(path/"curve_points.csv")==item["curve_sha256"],"Step 4 records")
        if deep:
            check(digest(path/"models/round_01.d3")==item["model_sha256"],"Step 4 model")
    for path,key,filename in (
        (S5/"analysis/short","source_sha256","sources.csv"),
        (S5/"analysis/mix_sources","source_sha256","sources.csv"),
        (S5/"analysis/mix_actions","source_sha256","sources.csv"),
        (S5/"features/mix","by_seed","by_seed.csv"),
        (S6/"analysis","windows_sha256","windows.csv"),
        (S7/"analysis","windows_sha256","windows.csv"),
    ):
        check(read(path/"audit.json")[key]==digest(path/filename),str(path/filename))
    fifo=S5/"analysis/fifo"
    for stem,h in read(fifo/"audit.json")["results"].items():
        check(digest(fifo/f"{stem}.csv")==h,"FIFO result "+stem)
    programs=set(ROOT.glob("*step[4567]*.py"))
    programs.update(ROOT/name for name in [
        "train.py","mountaincar_core.py","dataset_utils.py","experiment_state.py",
        "run_gpu_ablation.py","replot_loro_mountaincar.py","compare_pretrain_repeats.py",
        "compare_gpu_llm_random_seeds.py","compare_gpu_ablation_6000.py"])
    files=[S6/"matrix.png",S7/"readout.png",S7/"seeds.png"]
    for top in (s4,S5/"analysis",S5/"author_audit",S5/"features",S5/"figures",
                S6/"analysis",S6/"author_audit",S7/"analysis",S7/"snapshots"):
        files.extend(p for p in top.rglob("*") if p.suffix in (".json",".csv",".png",".npz"))
    inventory=[]
    for group,items in (("source",programs),("analysis",files)):
        for p in sorted(items,key=lambda p:p.as_posix()):
            inventory.append(dict(kind=group,path=p.relative_to(ROOT).as_posix(),sha256=digest(p)))
    return inventory


def offline_models(deep):
    """All 40 nominal offline checkpoints in the union of the two matrices."""
    result=[]
    for stage,base in ((6,S6),(7,S7)):
        for path in sorted((base/"pretraining").glob("*/provenance.json")):
            a=read(path)
            size,n,seed=a["size"],a["episodes"],a["seed"]
            fp=a["fingerprint"]
            check(seed in SEEDS and fp["versions"]==VERSIONS and fp["torch_threads"]==16 and
                  fp["resolved_device"]=="cuda:0" and fp["transition_format"]=="author_shift" and
                  fp["runner"]==digest(ROOT/f"prepare_step{stage}.py") and
                  fp["data_source"]==digest(ROOT/"audit_step6_cache.py"),"offline protocol")
            check(a["pretrain_seed_reset_after_data_construction"] and a["batch"]==256 and
                  a["gamma"]==.99 and a["lr"]==5e-5 and a["interval"]==200,"offline parameters")
            check(all(digest(ROOT/f)==h for f,h in fp["files"].items()),"offline dependencies")
            length=100 if size in ("7bcut","32b") else 200
            check(a["transitions"]==length*n and a["returns"]==[-length]*n,"offline data")
            for t,m in a["models"].items():
                p=ROOT/m["path"]
                if deep:
                    check(p.resolve().is_relative_to(ROOT) and digest(p)==m["sha256"],str(p))
                result.append(dict(stage=stage,arm=f"{size}_{n}_{t}",seed=seed,
                    offline_steps=int(t),transitions=n*length,reused=a["reused"],
                    provenance=path.relative_to(ROOT).as_posix(),provenance_sha256=digest(path),
                    corpus_sha256=fp["transition_corpus_sha256"],path=m["path"],
                    model_sha256=m["sha256"],runner_sha256=fp["runner"]))
    check(len(result)==len({(r["arm"],r["seed"]) for r in result})==40 and
          sum(r["reused"] for r in result)==15,"offline inventory")
    return result


def check_history(job, a, deep):
    group,path,arm,seed,k,mode,n,_=job
    fp=a["fingerprint"]
    if group=="boundaries":
        parent=ROOT/fp["parent"]
        if k>2:
            check(parent==path.parent/f"r{k-1}_carry","long parent directory")
        else:
            label={"llm":"LLM","random":"Random","policy":"On-policy pretrain"}[arm]
            record=read(R/"comparisons/step4_gpu251_5seed/sources.json")[f"{label}/{seed}"]
            check(parent==ROOT/record["directory"] and
                  record["model_sha256"]==fp["parent_model_sha256"],"archived parent")
        if k==2 and deep:
            check(digest(parent/"checkpoint.pkl")==fp["parent_sha256"] and
                  digest(parent/"models/round_01.d3")==fp["parent_model_sha256"] and
                  digest(parent/"models/initial.d3")==fp["initial_sha256"],"archived hashes")
        if k==2:
            return
    elif k>1:
        parent=path.parent/f"r{k-1}_main"
    else:
        return
    prior=read(parent/"progress.json")
    check(prior["checkpoint_sha256"]==fp["parent_sha256"] and prior["status"]=="complete",
          "parent checkpoint")
    if group=="boundaries":
        check(fp["parent_model_sha256"]==prior["model_sha256"],"parent model")
    if mode!="reset" and (group!="short" or arm in ARMS):
        check(a["start_step"]==prior["grad_step"],"continuous updates")


def verify(job,p,deep):
    group,path,arm,seed,k,mode,n,runner = job
    a = read(path/"provenance.json")
    fp = a["fingerprint"]
    check(p["status"]=="complete" and p["completed"]==n and
          p.get("blocks",p.get("online_blocks"))==n,"length")
    check((p["arm"],p["seed"],p.get("segment",0),p.get("mode",""))==(arm,seed,k,mode),"identity")
    check(all(p[key]==v for key,v in a["config"].items()),"config")
    check(fp["runner"]==digest(ROOT/runner) and fp["resolved_device"]=="cuda:0" and
          fp["versions"]==VERSIONS and fp["torch_threads"]==16,"runner or environment")
    for code,key in (("run_step5_boundary.py","boundary_lib"),("run_step5_short.py","short_lib"),
                     ("prepare_step7.py","prepare_lib"),("run_step5_controls.py","mix_lib")):
        if key in fp:
            check(digest(ROOT/code)==fp[key],code)
    for dep,value in fp["files"].items():
        if dep.endswith(".py"):
            check(digest(ROOT/dep)==value,dep)
    prefix = a.get("initial_returns",[])
    shown = group not in ("boundaries","controls","mix_sources","mix_actions")
    curve = path/("curve.csv" if shown else "online_scores.csv")
    check(p["curve_sha256"]==digest(curve),"curve SHA-256")
    with curve.open(encoding="utf-8",newline="") as stream:
        raw = list(csv.DictReader(stream))
    rewards = [float(x["reward"]) for x in raw]
    check(all(-200<=r<=-1 and r.is_integer() for r in rewards),"reward")
    if shown:
        check(len(raw)==300 and list(map(int,(v["point"] for v in raw)))==list(range(1,301)) and
              [v["phase"] for v in raw]==["prefix"]*(300-n)+["online"]*n and
              rewards[:-n]==prefix and p["score"]==sum(rewards),"display")
    else:
        check([int(v["block"]) for v in raw]==list(range(1,n+1)),"blocks")
        if group in ("controls","mix_sources","mix_actions"):
            check(p["online_290"]==sum(rewards[:290]),"control score")
            if group in ("mix_sources","mix_actions"):
                check(a["start_step"]==0 and a["buffer_count"]==2000 and p["grad_step"]==n*200
                      and p["target_update_interval"]==200 and p["pretrain_steps"]==0
                      and p["transition_format"]=="author_shift","mix treatment")
                anchor=S5/"controls"/f"mix200_{seed}"/"provenance.json"
                check(fp["reference"]==digest(anchor) and
                      a["initial_rng_sha256"]==read(anchor)["initial_rng_sha256"],"mix reference")
        else:
            check(prefix==[-200.]*10 and p["paper_300"]==sum(prefix)+sum(rewards[:290]),"paper score")
    check(rewards[-n]==p["first_online"] and p["grad_step"]>a["start_step"],"first point or Adam count")
    check(p["grad_step"]-a["start_step"]==200*n-(258 if a["buffer_count"]==0 else 0),
          "actual online updates")
    check_history(job,a,deep)
    initial=a.get("initial_model_sha256",a.get("start_model_sha256",""))
    if deep:
        check(digest(path/"checkpoint.pkl")==p["checkpoint_sha256"],"checkpoint")
        check(digest(path/f"models/b{n}.d3")==p["model_sha256"],"last model")
        if initial:
            check(digest(path/"models/b0.d3")==initial,"starting model")
    return dict(group=group,path=path.relative_to(ROOT).as_posix(),arm=arm,seed=seed,
                online_seed=p.get("online_seed",seed),segment=k,mode=mode,online_blocks=n,
                start_updates=a["start_step"],end_updates=p["grad_step"],buffer=a["buffer_count"],
                score=p.get("score",p.get("paper_300")),online_sum=sum(rewards[-n:]),
                provenance_sha256=digest(path/"provenance.json"),runner_sha256=fp["runner"],
                initial_model_sha256=initial,offline_sha256=fp.get("initial_sha256",""),
                offline_record_sha256=fp.get("offline_record_sha256",""),
                parent_sha256=fp.get("parent_sha256",""),
                curve_sha256=p["curve_sha256"],checkpoint_sha256=p["checkpoint_sha256"],
                model_sha256=p["model_sha256"])


def write_rows(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def compare_rows(path,rows):
    with path.open(encoding="utf-8",newline="") as stream:
        stored=list(csv.DictReader(stream))
    check(stored==[{k:"" if v is None else str(v) for k,v in r.items()} for r in rows],path.name)


def main(progress=False,deep=False,write=False):
    jobs = list(expected())
    check(len(jobs)==len({j[1] for j in jobs})==478,"job list")
    targets = Counter(job[0] for job in jobs)
    status,blocks,rows = Counter(),Counter(),[]
    for job in jobs:
        group,path = job[:2]
        try:
            if not (path/"progress.json").exists():
                check(progress,"missing")
                continue
            p = read(path/"progress.json")
            status[group]+=int(p["status"]=="complete" and p["completed"]==job[6])
            blocks[group]+=p["completed"]
            if not progress:
                rows.append(verify(job,p,deep))
        except Exception as e:
            raise ValueError(f"{path.relative_to(ROOT)}: {e}") from e
    for key,count in targets.items():
        print(f"{key:14} {status[key]:3} / {count:3}    {blocks[key]:6} blocks")
    if progress:
        return
    check(status==targets and sum(blocks.values())==302070,"complete inventory")
    modes=offline_models(deep)
    links={(r["arm"],r["seed"]):r for r in modes}
    for r in rows:
        if r["group"] in ("matrix","confirmation"):
            ref=links[r["arm"],r["seed"]]
            check(r["offline_sha256"]==ref["model_sha256"] and
                  r["offline_record_sha256"]==ref["provenance_sha256"],"offline link")
        elif r["group"]=="short" and r["arm"]=="llm":
            check(r["offline_sha256"]==links["7b_10_3000",r["seed"]]["model_sha256"],
                  "reused 7B ten-episode model")
    check(all(read(path)[key]==value for path,key,value in (
        (S5/"analysis/boundaries/audit.json","pairs",24),(S5/"analysis/short/audit.json","windows",190),
        (S5/"analysis/short/audit.json","raw_episodes",260),
        (S5/"analysis/short/audit.json","round_pairs",150),
        (S5/"analysis/controls/audit.json","runs",45),(S5/"features/transfer/audit.json","snapshots",200),
        (S5/"analysis/mix_sources/audit.json","new_runs",10),
        (S5/"analysis/mix_actions/audit.json","new_runs",10),
        (S5/"analysis/mix_actions/audit.json","groups",30),
        (S5/"features/mix/audit.json","snapshots",240),
        (S5/"features/mix/audit.json","reused",100),
        (S5/"analysis/fifo/audit.json","runs",30),
        (S5/"analysis/fifo/audit.json","fixed500",1920),
        (S6/"analysis/audit.json","windows",70),(S7/"analysis/audit.json","windows",150),
        (S7/"analysis/audit.json","early_fixed_starts",3520),
        (S7/"analysis/readout.json","rows",210))),"analysis coverage")
    manifest=S7/"inventory.csv"
    offline=S7/"offline_models.csv"
    weights=S7/"model_snapshots.csv"
    derived=S7/"analysis_files.csv"
    files=analysis_inventory(deep)
    if deep:
        snapshots_list=weights_inventory(jobs,rows)
    counts=dict(jobs=targets,blocks=blocks,total_jobs=len(rows),online_blocks=sum(blocks.values()),
                split_bootstrap_blocks=sum(x["arm"]=="split" for x in rows)*10,
                offline_models=len(modes),reused_offline_models=sum(r["reused"] for r in modes),
                model_snapshots=sum(1 for j in jobs for _ in snapshots(j)),
                analysis_files=Counter(f["kind"] for f in files),
                verifier_sha256=digest(Path(__file__)),device="cuda:0",versions=VERSIONS)
    if write:
        check(deep,"--write requires --deep")
        write_rows(manifest,rows)
        write_rows(offline,modes)
        write_rows(weights,snapshots_list)
        write_rows(derived,files)
        tmp=manifest.with_suffix(".tmp")
        info = dict(**counts,offline_sha256=digest(offline),manifest_sha256=digest(manifest),
                    model_snapshots_sha256=digest(weights),analysis_files_sha256=digest(derived))
        tmp.write_text(json.dumps(info,indent=2),encoding="utf-8")
        tmp.replace(S7/"inventory.json")
    else:
        compare_rows(manifest,rows)
        compare_rows(offline,modes)
        compare_rows(derived,files)
        if deep:
            compare_rows(weights,snapshots_list)
        info=read(S7/"inventory.json")
        check(info["manifest_sha256"]==digest(manifest) and info["offline_sha256"]==digest(offline)
              and info["model_snapshots_sha256"]==digest(weights)
              and info["analysis_files_sha256"]==digest(derived)
              and all(info[k]==v for k,v in counts.items()),"manifest")
    print(f"Step 4: 25 sources. Indexed {counts['model_snapshots']} snapshots and {len(files)} analysis/code files.")
    print("All completed runs agree with their source records.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--progress",action="store_true")
    cli.add_argument("--deep",action="store_true")
    cli.add_argument("--write",action="store_true")
    main(**vars(cli.parse_args()))
