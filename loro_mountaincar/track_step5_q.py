"""Exploratory Q-scale trace at saved milestones, using the same 64 starts.

A saved positive prediction is a diagnostic only. It is neither a training
target nor evidence of an exact onset time between two snapshots.
"""
import argparse
import numpy as np
import pandas as pd

from analyze_step5_values import OUT, query
from experiment_state import atomic_csv
from run_step5_boundary import ARMS, BLOCKS, MATRIX, SEED, SEEDS, check, read, sha
from run_step5_controls import INTERVAL, TRANSFER, folder
from run_step5_short import location


def snapshots(stage,seed):
    if stage == "short":
        for arm in ARMS:
            for k in range(1,6):
                path = location(arm,seed,k)
                yield arm,k,path,290
    else:
        for arm in [*INTERVAL,*TRANSFER]:
            path = folder(arm,seed)
            yield arm,1,path,BLOCKS if arm in INTERVAL else 1000


def main(stage,pilot=False):
    OUT.mkdir(parents=True,exist_ok=True)
    starts = pd.read_csv(MATRIX/"fixed_starts.csv")
    starts = starts[(starts.training_seed == SEED) & (starts.run=="LLM")].sort_values("seed")
    check(len(starts)==64, "fixed positions")
    values, times = [],[]
    for seed in [SEED] if pilot else SEEDS:
        arms = {}
        for arm,k,root,n in snapshots(stage,seed):
            progress = read(root/"progress.json")
            check(progress["completed"]==n and progress["status"]=="complete", "incomplete trace")
            file = root/("curve.csv" if stage=="short" else "online_scores.csv")
            check(sha(file)==progress["curve_sha256"],"trace curve")
            curve = pd.read_csv(file).reward.to_numpy()[-n:]
            previous = arms.setdefault(arm,[])
            offset = len(previous)
            previous.extend(curve.tolist())
            for block in [0,1,10,50,100,200,290,300,500,1000,2500,BLOCKS]:
                path = root / f"models/b{block}.d3"
                if (not path.is_file() or block > n or (block==0 and k>1)):
                    continue
                a,q = query(path,starts.start.to_numpy(),single=True)
                t = offset+block
                y = np.array(previous[max(0,t-10):t])
                values.append(dict(arm=arm,seed=seed,segment=k,block=block,total_online=t,
                    min_q=q.min(),max_q=q.max(),median_q=np.median(q),n_positive=(q>0).sum(),
                    most_common_action=np.bincount(a,minlength=3).max(),reward=curve[block-1] if block else None,
                    trailing10=y.mean() if len(y)==10 else None,model_sha256=sha(path)))
        for arm,y in arms.items():
            r = pd.Series(y)
            def first(mask):
                ix = np.flatnonzero(mask)
                return int(ix[0]+1) if len(ix) else None
            z = pd.DataFrame([d for d in values if d["seed"]==seed and d["arm"]==arm and d["total_online"]>=10])
            times.append(dict(arm=arm,seed=seed,blocks=len(y),first_improvement=first(r>-200),
                first170=first(r.rolling(10).mean()>=-170),last100=r.tail(100).mean(),
                first_sampled_median_positive=z.loc[z.median_q>0,"total_online"].min(),
                first_sampled_median_gt100=z.loc[z.median_q>100,"total_online"].min(),
                peak_median_q=z.median_q.max(),final_median_q=z.median_q.iloc[-1]))
        print(seed,flush=True)
    trace = pd.DataFrame(values)
    events = pd.DataFrame(times)
    tag = stage+("_pilot" if pilot else "")
    atomic_csv(OUT / f"{tag}_trace.csv",trace)
    atomic_csv(OUT / f"{tag}_events.csv",events)
    print(events.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["short","controls"])
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    main(args.stage,args.pilot)
