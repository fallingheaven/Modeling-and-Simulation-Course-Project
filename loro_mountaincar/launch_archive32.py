"""Finite paired replication jobs; no loop over unfinished tasks or duplicate jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess
import sys
import time

from improvement_data import ROOT,WORK
from prompt_pair import ensure,digest,read,save
from train_archive32 import ARMS,seeds,reused,checked,run_path


def job(arm,s):
    path=run_path(arm,s)
    flag=path/'progress.json'
    if reused(arm,s) or (flag.is_file() and read(flag)['status']=='complete'):
        checked(arm,s)
        print('REUSE',arm,s,flush=True)
        return
    log=WORK/f'archive_{arm}_{s}.log'
    start=time.monotonic()
    print('START',arm,s,flush=True)
    with log.open('ab') as f:
        proc=subprocess.run([sys.executable,'-B','-u','train_archive32.py',arm,str(s)],cwd=ROOT,
              stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    ensure(proc.returncode==0,'job failed, see '+str(log))
    values=checked(arm,s)
    elapsed=time.monotonic()-start
    save(path/'timing.json',dict(seconds=elapsed,sha256=digest(log)))
    print('DONE',arm,s,round(sum(values)/len(values),4),round(elapsed,2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',choices=ARMS,nargs='+')
    p.add_argument('--workers',type=int,choices=(1,2,3),default=2)
    args=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    todo=[(a,s) for a in args.arms for s in seeds(a)]
    ensure(len(todo)==len(set(todo)),'duplicate writer')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(job,a,s) for a,s in todo]
        for j in as_completed(jobs):
            try:
                j.result()
            except Exception:
                for f in jobs:
                    f.cancel()
                raise


if __name__=='__main__':
    main()
