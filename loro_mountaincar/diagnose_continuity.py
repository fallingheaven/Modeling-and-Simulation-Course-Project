"""Apply the original JSon replay diagnostic to the matched JSboth intervention."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_score_drift import replay, aggregate, TIMES, GAMMA
from experiment_state import atomic_csv
from improvement_data import ROOT, SEEDS
from mountaincar_jev_score import CACHE_SHA
from prompt_pair import digest, read, save, ensure
from run_step5_boundary import enforce_environment
from train import ExperimentConfig
from train_continuity import DIR, ARM, paths, verified

HERE = DIR/'replay'


def one(s, audit_only):
    verified(s,True)
    _,folder=paths(s)
    models=pd.read_csv(folder/'models.csv').set_index('block')
    test=pd.read_csv(folder/'fixed.csv',float_precision='round_trip')
    chunks=[]
    for b in TIMES:
        model=models.loc[b]
        source=ROOT/model.path
        ensure(model.scheduled==1 and model.seed==s and model.arm==ARM and digest(source)==model.sha256,
               'unverified source')
        tag=dict(arm=ARM,seed=s,block=b,weights=model.sha256,cache=CACHE_SHA,
                 score_code=digest(ROOT/'mountaincar_jev_score.py'),
                 engine=digest(ROOT/'diagnose_score_drift.py'),gamma=GAMMA,code=digest(Path(__file__)))
        p=HERE/f'{s}_b{b}.csv'
        if not p.with_suffix('.json').exists() and not audit_only:
            replay(source,tag,p)
        ensure(read(p.with_suffix('.json'))==dict(**tag,table=digest(p)),'invalid cache')
        d=pd.read_csv(p,float_precision='round_trip')
        parent=test[test.block.eq(b)].sort_values('eval_seed')
        np.testing.assert_array_equal(d.eval_seed,np.arange(100000,100064))
        for name in ('eval_seed','seed','block','start','peak','success','reward','left','coast','right'):
            np.testing.assert_array_equal(d[name],parent[name])
        np.testing.assert_array_equal(-d.reward,d.positive_change+d.negative_change+d.steady)
        np.testing.assert_allclose(d.discounted,d.discounted_before_goal+d.terminal_contribution)
        chunks.append(d)
    return pd.concat(chunks,ignore_index=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    if not args.verify:
        HERE.mkdir(parents=True,exist_ok=True)
        enforce_environment(ExperimentConfig(device='cuda'))
    runs=[]; rows=[]
    for s in SEEDS:
        data=one(s,args.verify)
        runs.append(data)
        rows.append(dict(seed=str(s),**aggregate(data)))
        print(s,rows[-1],flush=True)
    data=pd.concat(runs,ignore_index=True)
    rows.append(dict(seed='all',**aggregate(data)))
    group=data.groupby('block').agg(n=('success','size'),reached=('success','sum'),native=('reward','mean'),
          discounted=('discounted','mean'),sum_scores=('score','mean'),terminal=('terminal_contribution','mean'),
          peak=('peak','mean'),aligned=('with_motion','mean'),left_near_flag=('left_near_flag','mean')).reset_index()
    hashes={}
    for label,table in [('changes',pd.DataFrame(rows)),('by_block',group)]:
        p=HERE/f'{label}.csv'
        if not args.verify:
            atomic_csv(p,table)
        pd.testing.assert_frame_equal(pd.read_csv(p,float_precision='round_trip'),table,check_dtype=False)
        hashes[label]=digest(p)
    meta=dict(script=digest(Path(__file__)),episodes=len(data),files=hashes)
    if not args.verify:
        save(HERE/'audit.json',meta)
    ensure(read(HERE/'audit.json')==meta,'manifest')
    print(group.round(3).to_string(index=False))
    print(rows[-1])


if __name__=='__main__':
    main()
