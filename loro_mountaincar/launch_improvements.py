"""Finite GPU queue. One writer per arm/seed. Never writes in the baseline paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import time
from improvement_data import (ARMS, ROOT, WORK, SEEDS, horizon, old, complete,
                              dest, ensure, read)
from prompt_pair import save,digest


def task(a,s,extend):
    end=1000 if extend else horizon(a)
    here=dest(a,s,end)
    name=f'{a}_{s}_{end}'
    log=WORK/f'{name}.log'
    stat=here/'progress.json'
    if (old(a,s) and not extend) or (stat.exists() and read(stat)['status']=='complete'):
        complete(a,s,end)
        print('REUSE',name,flush=True)
        return
    cmd=[sys.executable,'-u','-B','train_improvements.py',a,str(s)]
    if extend:
        cmd+=['--extend']
    print('START',name,flush=True)
    start=time.monotonic()
    with log.open('ab') as f:
        result=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    ensure(result.returncode==0,'failed '+name+' see '+str(log))
    vals=complete(a,s,end)
    save(here/'timing.json',dict(seconds=time.monotonic()-start,sha256=digest(log)))
    print('DONE',name,round(sum(vals)/end,4),round(time.monotonic()-start,2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--workers',type=int,default=2,choices=(1,2,3,4))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--extend',action='store_true')
    opts=p.parse_args()
    tasks=[(a,s,opts.extend) for a in opts.arms for s in opts.seeds]
    ensure(len(tasks)==len(set(tasks)),'duplicate writers')
    WORK.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        jobs=[pool.submit(task,*t) for t in tasks]
        for j in as_completed(jobs):
            try:
                j.result()
            except Exception:
                for x in jobs:
                    x.cancel()
                raise


if __name__=='__main__':
    main()
