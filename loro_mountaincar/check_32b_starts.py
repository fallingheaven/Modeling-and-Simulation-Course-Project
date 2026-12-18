"""Test 32B replications on 320 additional starts per model, exactly one state per predict."""
import argparse
from pathlib import Path
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from analyze_teacher_lookup import SPLITS
from experiment_state import atomic_csv
from improvement_data import ROOT, OUT
from prompt_pair import digest, ensure, read, save
from run_step5_boundary import DEVICE, enforce_environment
from train import ExperimentConfig, load_pretrained_ddqn
from train_archive32 import CHECK, folder, seeds, run_path

STARTS = tuple(SPLITS['check'])
MARKS = (0,10,50,270)
HERE = OUT/'archive32'/'starts320'


@torch.no_grad()
def one(model_path, output, meta):
    agent = load_pretrained_ddqn(model_path, DEVICE)
    ensure(agent.impl.device == DEVICE and agent.config.target_update_interval == 200, 'unexpected device or config')
    env = gym.make('MountainCar-v0')
    result = []
    try:
        for s in STARTS:
            x,_ = env.reset(seed=s)
            start = peak = float(x[0])
            counts = [0,0,0]
            ret = 0.
            for step in range(1,201):
                act = int(agent.predict(x[None,:])[0])
                counts[act] += 1
                x,reward,goal,limit,_ = env.step(act)
                ret += reward
                peak = max(peak,float(x[0]))
                if goal or limit:
                    break
            ensure((limit or goal) and ret == -step, 'wrong reward or duration')
            result.append(dict(arm=meta['arm'],seed=meta['seed'],block=meta['block'],reset=s,
                    start=start,peak=peak,reward=ret,reached=int(goal),truncated=int(limit),
                    left=counts[0],coast=counts[1],right=counts[2]))
    finally:
        env.close()
    ensure(digest(model_path)==meta['model'],'snapshot changed')
    atomic_csv(output,pd.DataFrame(result))
    save(output.with_suffix('.json'),dict(**meta,table=digest(output)))


def validated(path, meta):
    stamp=read(path.with_suffix('.json'))
    ensure(stamp==dict(**meta,table=digest(path)), 'invalid cache '+str(path))
    df=pd.read_csv(path,float_precision='round_trip')
    for k in ('arm','seed','block'):
        ensure(df[k].eq(meta[k]).all(),'wrong case')
    np.testing.assert_array_equal(df.reset,STARTS)
    np.testing.assert_array_equal(df.left+df.coast+df.right,-df.reward)
    ensure(df.reward.between(-200,-1).all() and df.reached.isin([0,1]).all()
           and df.truncated.isin([0,1]).all() and (df.reached+df.truncated>=1).all()
           and (df.truncated.eq(1)==df.reward.eq(-200)).all(),'invalid episode')
    return df


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ready',action='store_true')
    p.add_argument('--verify',action='store_true',help='audit files without inference or writes')
    args=p.parse_args()
    if not args.verify:
        enforce_environment(ExperimentConfig(device='cuda'))
        HERE.mkdir(parents=True,exist_ok=True)
    ensure(STARTS==tuple(range(940000,940320)),'reset set changed')
    rows=[]
    starts=None
    hashes={}
    for arm in CHECK:
        for s in seeds(arm):
            test=folder(arm,s)/'tests'
            if args.ready and not (test/'summary.json').exists():
                continue
            control=read(test/'summary.json')
            ensure(control['source']==digest(run_path(arm,s)/'curve.csv') and
                   control['files']['models']==digest(test/'models.csv'),'wrong model index')
            files=pd.read_csv(test/'models.csv').set_index('block')
            for b in MARKS:
                r=files.loc[b]
                model=ROOT/r.path
                ensure(digest(model)==r.sha256 and r.scheduled==1 and r.arm==arm and r.seed==s,
                       'wrong file or off-schedule')
                meta=dict(arm=arm,seed=s,block=b,model=r.sha256,code=digest(Path(__file__)))
                path=HERE/f'{arm}_{s}_b{b}.csv'
                if not path.with_suffix('.json').is_file() and not args.verify:
                    one(model,path,meta)
                t=validated(path,meta)
                hashes[path.name]=digest(path)
                if starts is None:
                    starts=t.start.to_numpy()
                np.testing.assert_array_equal(t.start,starts)
                rows.append(dict(arm=arm,seed=s,block=b,n=len(t),reached=int(t.reached.sum()),
                            average=float(t.reward.mean()),earlier=int(t.reward.gt(-200).sum()),
                            sha256=r.sha256))
            print(arm,s,[r['reached'] for r in rows[-4:]],flush=True)
    if not rows:
        ensure(args.ready,'no tests')
        return
    frame=pd.DataFrame(rows)
    grouped=frame.groupby(['arm','block'],sort=False).agg(seeds=('seed','size'),n=('n','sum'),
                     reached=('reached','sum'),average=('average','mean'),earlier=('earlier','sum')).reset_index()
    if not args.ready:
        ensure(len(rows)==60 and len(grouped)==12 and grouped.n.eq(1600).all(),'missing models')
    for name,table in [('by_seed',frame),('by_arm',grouped)]:
        sub=HERE/(name+'.csv')
        if args.verify:
            pd.testing.assert_frame_equal(pd.read_csv(sub,float_precision='round_trip'),table,check_dtype=False)
        else:
            atomic_csv(sub,table)
        hashes[sub.name]=digest(sub)
    manifest=dict(complete=len(rows)==60,model_count=len(rows),samples=len(rows)*len(STARTS),files=hashes)
    if args.verify:
        ensure(read(HERE/'audit.json')==manifest,'manifest mismatch')
    else:
        save(HERE/'audit.json',manifest)
    print(grouped.round(3).to_string(index=False))


if __name__=='__main__':
    main()
