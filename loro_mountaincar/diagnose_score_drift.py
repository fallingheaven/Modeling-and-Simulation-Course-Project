"""Post-hoc replay of stored JSon policies. No updates, no external service."""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from experiment_state import atomic_csv
from improvement_data import ROOT,OUT,SEEDS
from mountaincar_jev_score import context,SCORES,CACHE_SHA
from prompt_pair import ensure,read,save,digest
from run_step5_boundary import DEVICE,enforce_environment
from train import ExperimentConfig,load_pretrained_ddqn
from train_followups import local

FOLDER=OUT/'jev_score'/'replay'
TIMES=(100,200,290)
GAMMA=.99


@torch.no_grad()
def replay(model_path,signature,store):
    agent=load_pretrained_ddqn(model_path,DEVICE)
    ensure(agent.config.gamma==GAMMA and agent.impl.device==DEVICE,'wrong model')
    env=gym.make('MountainCar-v0')
    episodes=[]
    try:
        for start in range(100000,100064):
            x,_=env.reset(seed=start)
            initial=peak=float(x[0])
            rewards=[]
            counts=[0,0,0]
            up=down=steady=aligned=right_stop=0
            for i in range(200):
                action=int(agent.predict(x[None,:])[0])
                counts[action]+=1
                y,native,reached,limit,_=env.step(action)
                ensure(native==-1.0,'unexpected environment reward')
                key=context(x,y,reached)
                rewards.append(SCORES[key])
                up+=int(key[1]>2)
                down+=int(key[1]<2)
                steady+=int(key[1]==2)
                aligned+=int(x[1]!=0 and ((x[1]<0 and action==0) or (x[1]>0 and action==2)))
                right_stop+=int(x[0]>=.4 and action==0)
                x=y
                peak=max(peak,float(x[0]))
                if reached or limit:
                    break
            n=len(rewards)
            ensure((limit or reached) and sum(counts)==up+down+steady==n,'invalid trajectory')
            discounted=sum(GAMMA**i*v for i,v in enumerate(rewards))
            bonus=GAMMA**(n-1)*int(reached)
            episodes.append(dict(seed=signature['seed'],block=signature['block'],eval_seed=start,
                    start=initial,peak=peak,reward=-n,success=int(reached),left=counts[0],coast=counts[1],right=counts[2],
                    score=sum(rewards),discounted=discounted,terminal_contribution=bonus,
                    discounted_before_goal=discounted-bonus,positive_change=up,negative_change=down,steady=steady,
                    with_motion=aligned,left_near_flag=right_stop))
    finally:
        env.close()
    ensure(digest(model_path)==signature['weights'],'snapshot changed')
    atomic_csv(store,pd.DataFrame(episodes))
    save(store.with_suffix('.json'),dict(**signature,table=digest(store)))


def read_case(s,b,verify):
    test=local('JSon',s)/'tests'
    ref=read(test/'summary.json')
    ensure(ref['arm']=='JSon' and ref['seed']==s and all(digest(test/(k+'.csv'))==v for k,v in
        ref['files'].items()),'unverified starting point')
    f=pd.read_csv(test/'fixed.csv',float_precision='round_trip')
    f=f[f.block.eq(b)].sort_values('eval_seed')
    meta=pd.read_csv(test/'models.csv').set_index('block').loc[b]
    model=ROOT/meta.path
    ensure(digest(model)==meta.sha256 and meta.scheduled==1,'missing preset snapshot')
    signature=dict(seed=s,block=b,weights=meta.sha256,cache=CACHE_SHA,
                   score_code=digest(ROOT/'mountaincar_jev_score.py'),code=digest(Path(__file__)))
    p=FOLDER/f'JSon_{s}_b{b}.csv'
    if not verify and not p.with_suffix('.json').exists():
        replay(model,signature,p)
    ensure(read(p.with_suffix('.json'))==dict(**signature,table=digest(p)),'wrong replay')
    rows=pd.read_csv(p,float_precision='round_trip')
    np.testing.assert_array_equal(rows.eval_seed,np.arange(100000,100064))
    for k in ['seed','block','eval_seed','start','peak','reward','success','left','coast','right']:
        np.testing.assert_array_equal(f[k],rows[k])
    np.testing.assert_array_equal(-rows.reward,rows.positive_change+rows.negative_change+rows.steady)
    np.testing.assert_allclose(rows.discounted,rows.terminal_contribution+rows.discounted_before_goal)
    return rows


def aggregate(group):
    by_start=group.pivot(index=['seed','eval_seed'],columns='block',values=['success','discounted','score','reward'])
    loss=(by_start.success[100]==1)&(by_start.success[290]==0)
    gain=by_start.discounted[290]-by_start.discounted[100]
    raw=by_start.score[290]-by_start.score[100]
    return dict(tests=len(loss),lost=int(loss.sum()),gained=int(((by_start.success[100]==0)&
        (by_start.success[290]==1)).sum()),lost_but_discounted_up=int((loss & gain.gt(0)).sum()),
        lost_but_sum_up=int((loss & raw.gt(0)).sum()),delta_discounted=gain.mean(),
        delta_native=(by_start.reward[290]-by_start.reward[100]).mean())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ready',action='store_true')
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    if not a.verify:
        enforce_environment(ExperimentConfig(device='cuda'))
        FOLDER.mkdir(exist_ok=True)
    data=[]; reports=[]
    for s in SEEDS:
        if a.ready and not (local('JSon',s)/'tests/summary.json').exists():
            continue
        g=pd.concat([read_case(s,b,a.verify) for b in TIMES],ignore_index=True)
        reports.append(dict(seed=str(s),**aggregate(g)))
        data.append(g)
        print(s,reports[-1],flush=True)
    ensure(data and (a.ready or len(data)==5),'incomplete runs')
    df=pd.concat(data,ignore_index=True)
    reports.append(dict(seed='all',**aggregate(df)))
    stats=dict(n=('success','size'),reached=('success','sum'),native=('reward','mean'),
        discounted=('discounted','mean'),sum_scores=('score','mean'),terminal=('terminal_contribution','mean'),
        positive=('positive_change','mean'),negative=('negative_change','mean'),peak=('peak','mean'),
        coast=('coast','mean'),aligned=('with_motion','mean'),left_near_flag=('left_near_flag','mean'))
    items=dict(by_block=df.groupby('block').agg(**stats).reset_index(),
               by_seed=df.groupby(['seed','block']).agg(**stats).reset_index(),changes=pd.DataFrame(reports))
    hashes={}
    for name,x in items.items():
        p=FOLDER/(name+'.csv')
        if not a.verify:
            atomic_csv(p,x)
        pd.testing.assert_frame_equal(pd.read_csv(p,float_precision='round_trip'),x,check_dtype=False)
        hashes[name]=digest(p)
    stamp=dict(files=hashes,script=digest(Path(__file__)),seeds=len(data),complete=len(data)==5)
    if a.verify:
        ensure(read(FOLDER/'audit.json')==stamp,'wrong manifest')
    else:
        save(FOLDER/'audit.json',stamp)
    print(items['by_block'].round(3).to_string(index=False))
    print(reports[-1])


if __name__=='__main__':
    main()
