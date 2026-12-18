"""Run a finite, ordered list of post-design controls, skipping verified outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time

from improvement_data import ROOT,WORK,SEEDS
from prompt_pair import read,ensure,digest,save
from train_followups import ARMS,MORE,allowed,local,finished


def run_job(arm,seed):
    folder=local(arm,seed)/'run'
    status=folder/'progress.json'
    if status.exists() and read(status)['status']=='complete':
        finished(arm,seed)
        print('REUSE',arm,seed,flush=True)
        return
    log=WORK/f'extra_{arm}_{seed}.log'
    start=time.monotonic()
    print('START',arm,seed,flush=True)
    with log.open('ab') as fp:
        proc=subprocess.run([sys.executable,'-B','-u','train_followups.py',arm,str(seed)],
            cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    ensure(proc.returncode==0,'job failed, see '+str(log))
    y=finished(arm,seed)
    sec=time.monotonic()-start
    save(folder/'timing.json',dict(seconds=sec,sha256=digest(log)))
    print('DONE',arm,seed,round(sum(y)/len(y),4),round(sec,1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--workers',type=int,default=1,choices=(1,2,3))
    p.add_argument('--new',action='store_true')
    a=p.parse_args()
    seeds=MORE if a.new else SEEDS
    ensure(len(set(a.arms))==len(a.arms) and all(allowed(arm,s) for arm in a.arms for s in seeds),
           'duplicate or misplaced arm')
    WORK.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for arm in a.arms:
            jobs=[pool.submit(run_job,arm,s) for s in seeds]
            for job in jobs:
                try:
                    job.result()
                except Exception:
                    for task in jobs:
                        task.cancel()
                    raise


if __name__=='__main__':
    main()
