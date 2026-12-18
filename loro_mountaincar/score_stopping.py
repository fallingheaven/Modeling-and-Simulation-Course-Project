"""Read out the first original ten-block threshold and the terminal JSon controller."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_32b_starts import STARTS, one, validated
from experiment_state import atomic_csv
from improvement_data import OUT,ROOT,SEEDS
from prompt_pair import ensure,read,digest,save
from run_step5_boundary import enforce_environment
from train import ExperimentConfig
from train_followups import local
from verify_improvements import measure,csvrows

OUTPUT=OUT/'jev_score'/'stopping'


def collect(seed,verify):
    exp=local('JSon',seed)
    folder=exp/'run'
    control=exp/'tests'
    meta=read(control/'summary.json')
    ensure(meta['arm']=='JSon' and meta['seed']==seed and meta['source']==digest(folder/'curve.csv')
           and digest(control/'models.csv')==meta['files']['models'],'invalid input')
    y=[float(r['reward']) for r in csvrows(folder/'curve.csv') if r['phase']=='online']
    cutoff=measure(y)['rolling170']
    ensure(len(y)==290 and cutoff==meta['rolling170'] and 10<=cutoff<290, 'threshold missing')
    models=pd.read_csv(control/'models.csv').set_index('block')
    results={}
    for name,b in [('first170',cutoff),('end',290)]:
        row=models.loc[b]
        path=ROOT/row.path
        ensure(digest(path)==row.sha256 and row.arm=='JSon' and row.seed==seed,'invalid checkpoint')
        ensure((b==290 and row.scheduled==1) or (b==cutoff and row.rolling_event==1),'unmarked snapshot')
        spec=dict(arm='JSon',seed=seed,block=b,model=row.sha256,code=digest(Path(__file__)),
                  evaluator=digest(ROOT/'check_32b_starts.py'))
        dest=OUTPUT/f'{seed}_{name}.csv'
        if not verify and not dest.with_suffix('.json').exists():
            one(path,dest,spec)
        results[name]=validated(dest,spec)
    x,z=results.values()
    np.testing.assert_array_equal(x.start,z.start)
    np.testing.assert_array_equal(x.reset,z.reset)
    return dict(seed=seed,first_block=cutoff,steps_to_threshold=200*cutoff,n=len(x),
                reached_first=int(x.reached.sum()),reached_end=int(z.reached.sum()),
                reward_first=float(x.reward.mean()),reward_end=float(z.reward.mean()),
                lost=int((x.reached.gt(z.reached)).sum()),gained=int((z.reached.gt(x.reached)).sum()),
                first_model=models.loc[cutoff].sha256,end_model=models.loc[290].sha256)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true')
    opts=cli.parse_args()
    if not opts.verify:
        OUTPUT.mkdir(exist_ok=True)
        enforce_environment(ExperimentConfig(device='cuda'))
    ensure(STARTS==tuple(range(940000,940320)),'wrong reset range')
    values=[]
    for seed in SEEDS:
        row=collect(seed,opts.verify)
        print(seed,row['first_block'],row['reached_first'],row['reached_end'],flush=True)
        values.append(row)
    data=pd.DataFrame(values)
    p=OUTPUT/'by_seed.csv'
    if not opts.verify:
        atomic_csv(p,data)
    pd.testing.assert_frame_equal(pd.read_csv(p,float_precision='round_trip'),data,check_dtype=False)
    counts={k:int(data[k].sum()) for k in ['n','reached_first','reached_end','lost','gained']}
    counts.update({k:float(data[k].mean()) for k in ['reward_first','reward_end','steps_to_threshold']})
    stats=dict(totals=counts,table=digest(p),script=digest(Path(__file__)),seeds=list(SEEDS))
    f=OUTPUT/'audit.json'
    if opts.verify:
        ensure(read(f)==stats,'checksum mismatch')
    else:
        save(f,stats)
    print(counts)


if __name__=='__main__':
    main()
