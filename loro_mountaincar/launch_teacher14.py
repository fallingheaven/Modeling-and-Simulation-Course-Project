"""Finite batches of 14B DDQN runs. Verify old 7B runs instead of refitting them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time

from prompt_pair import ROOT,SEEDS,digest,ensure,read,save
from teacher14_common import CACHE,DATA,series,trained
from train_teacher14 import all_floor,finished


def job(task):
    a,s,end,stop=task
    label=f"{a}_{s}_{end}"
    dest=trained(a,s,f"b{end}")
    target=stop or end
    if (dest/"progress.json").is_file():
        p=read(dest/"progress.json")
        if p["status"]=="complete":
            finished(a,s,end)
            print("SKIP",label,flush=True)
            return
        if p["completed"]>=target and target<end:
            print("Already at",label,p["completed"],flush=True)
            return
    ensure(a!="A" or end==1000,"protected baseline")
    cmd=[sys.executable,"-B","-u","train_teacher14.py",a,str(s),"--total",str(end)]
    if stop:
        cmd+=["--stop",str(stop)]
    log=CACHE/f"{label}.log"
    print("START",label,flush=True)
    start=time.monotonic()
    with log.open("ab") as stream:
        process=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    ensure(process.returncode==0,f"training error: see {log}")
    p=read(dest/"progress.json")
    ensure(p["completed"]==target and p["status"]==("complete" if target==end else "paused"),label)
    if target==end:
        finished(a,s,end)
    seconds=time.monotonic()-start
    save(dest/f"timing_{target}.json",dict(elapsed=seconds,log=digest(log),target=target))
    print("DONE",label,target,"seconds",round(seconds,1),flush=True)


def jobs(end,limit,stop):
    n={k:len(series(k,0)["actions"]) for k in ("A","C")}
    ensure(n["A"]==2000 and n["C"]<=2000,"invalid action count")
    for seed in SEEDS:
        finished("A",seed,290)
    if end==1000:
        ensure(all_floor(),"extension criterion not met")
        arms=["A","C"]
    else:
        arms=["C"]
        if n["C"]<n["A"]:
            arms.append("Aeq")
    return [(a,s,end,stop) for i,s in enumerate(SEEDS[:limit]) for a in (arms if i%2==0 else arms[::-1])]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--total",type=int,default=290,choices=(290,1000))
    cli.add_argument("--first",type=int,default=5,choices=range(1,6))
    cli.add_argument("--workers",type=int,default=2,choices=range(1,6))
    cli.add_argument("--stop",type=int)
    args=cli.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    work=jobs(args.total,args.first,args.stop)
    print("Jobs",work,flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job,work))
