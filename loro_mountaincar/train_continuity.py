"""Continue the existing JSoff pretraining with the same frozen Score training signal."""
import argparse
from collections import Counter
from pathlib import Path
import time
import numpy as np

from experiment_state import load_checkpoint
from improvement_data import ROOT,OUT,SEEDS
from mountaincar_jev_score import CACHE_SHA
from prompt_pair import digest,read,save,ensure
from run_step5_boundary import DEVICE, new_buffer, reload_offline, rng_signature
from run_step5_short import publish,snapshot
from step5_metrics import same_model
from train import double_dqn_config,make_env_pair,seed_everything
from train_followups import finished,local,prepare,score_block
from train_improvements import MARKS,native
from train_teacher14 import events
from verify_improvements import check_case

ARM='JSboth'
DIR=OUT/'jev_score/continuity'
HORIZON=290


def paths(s):
    ensure(s in SEEDS,'unknown seed')
    p=DIR/str(s)
    return p/'run',p/'tests'


def verified(s,deep=False):
    p,t=paths(s)
    anchor,stats,y,_=check_case('continuity',ARM,s,HORIZON,p,t,deep)
    parent=local('JSoff',s)
    ref=read(parent/'run/provenance.json')
    info=read(p/'provenance.json')
    key=info['fingerprint']
    ensure(key['script']==digest(Path(__file__)) and key['online_reward']==CACHE_SHA and
           key['parent']==digest(parent/'run/provenance.json') and key['engine']==digest(ROOT/'train_followups.py')
           and key['initial_sha256']==digest(parent/'offline/model_3000.d3')==ref['fingerprint']['initial_sha256'],
           'training source')
    ensure(anchor==(ref['start_rng'],ref['ready_rng']) and info['config']['arm']==ARM
           and info['start_model_sha256']==digest(p/'models/b0.d3'),'wrong start')
    accounting=read(p/'accounting.json')
    ensure(sum(x['n'] for x in accounting['counts'])==200*HORIZON and 256<=accounting['offset']<=260,
           'training reward count')
    ensure(read(p/'progress.json')['grad_step']==3000+HORIZON*200-accounting['offset'],'update count')
    for label,b in events(y).items():
        ev=read(p/f'event_b{b}.json')
        ensure(label in ev['names'] and ev['reward']==y[b-1] and ev['model_sha256']==digest(p/f'models/b{b}.d3'),
               'event mismatch')
    return y


def initialize(s):
    p,_=paths(s)
    source=local('JSoff',s)
    previous=finished('JSoff',s)
    finished('JSon',s)
    ensure((source/'offline/provenance.json').is_file(),'JSoff pretraining missing')
    # prepare only reads an existing, verified JSoff artifact.
    weights,ret,old,cfg=prepare('JSoff',s)
    reference=read(source/'run/provenance.json')
    ensure(reference['fingerprint']==dict(old,initial_sha256=digest(weights)) and
           ret==reference['initial_returns']==[-200.]*10,'unmatched pretraining')
    cfg.seed=s+10000
    spec=dict(arm=ARM,seed=s,online_seed=cfg.seed,online_blocks=HORIZON,target_update_interval=200)
    fp=dict(script=digest(Path(__file__)),engine=digest(ROOT/'train_followups.py'),online_reward=CACHE_SHA,
            initial_sha256=digest(weights),parent=digest(source/'run/provenance.json'),js_offline=old)
    if (p/'checkpoint.pkl').is_file():
        st=load_checkpoint(p/'checkpoint.pkl',spec,fp)
        native(st['model'],200)
        ensure(st['rewards'][:1]==previous[:min(1,len(st['rewards']))],'first block mismatch')
        return st,cfg
    (p/'models').mkdir(parents=True,exist_ok=True)
    seed_everything(cfg.seed)
    envs=make_env_pair(cfg,cfg.seed)
    envs[0].action_space.seed(cfg.seed)
    start=rng_signature(envs)
    model=double_dqn_config(cfg,200).create(device=DEVICE)
    model.build_with_env(envs[0])
    reload_offline(model,weights)
    native(model,200)
    seed_everything(cfg.seed)
    ensure(start==rng_signature(envs)==reference['start_rng'],'start RNG')
    replay=new_buffer(envs[0],cfg)
    ready=rng_signature(envs)
    ensure(ready==reference['ready_rng'] and replay.transition_count==0 and model.grad_step==3000,'online setup')
    snap=p/'models/b0.d3'
    snapshot(snap,model)
    same_model(snap,source/'run/models/b0.d3')
    ensure(ready==rng_signature(envs),'serialization changed RNG')
    save(p/'provenance.json',dict(config=spec,fingerprint=fp,start_step=3000,buffer_count=0,
                                  start_rng=start,ready_rng=ready,initial_returns=ret,start_model_sha256=digest(snap)))
    st=dict(config=spec,fingerprint=fp,model=model,envs=envs,buffer=replay,initial_returns=ret,
             rewards=[],counts=Counter(),offset=None)
    publish(p,st,'running')
    return st,cfg


def run(s,limit=HORIZON):
    p,_=paths(s)
    progress=p/'progress.json'
    if progress.exists() and read(progress)['status']=='complete':
        verified(s,True)
        print('REUSE',ARM,s,flush=True)
        return
    print('START',ARM,s,flush=True)
    timer=time.monotonic()
    st,cfg=initialize(s)
    y=st['rewards']
    first=len(y)
    try:
        ensure(first<=limit<=HORIZON,'invalid resume boundary')
        agent=st['model']
        for b in range(first+1,limit+1):
            reward=float(score_block(st,cfg))
            ensure(-200<=reward<=-1 and reward==int(reward),'non-native evaluation')
            y.append(reward)
            if b==1:
                ref=read(local('JSoff',s)/'run/progress.json')['first_online']
                ensure(reward==ref and agent.grad_step==3000,'first block must equal JSoff')
            if b==2:
                st['offset']=3400-agent.grad_step
                ensure(256<=st['offset']<=260,'warm up')
            if b>=2:
                ensure(agent.grad_step==3000+200*b-st['offset'],'gradient steps')
            hits=[k for k,v in events(y).items() if v==b]
            if b in MARKS or hits:
                snap=p/f'models/b{b}.d3'
                before=rng_signature(st['envs'])
                snapshot(snap,agent)
                ensure(before==rng_signature(st['envs']),'save altered RNG')
                if hits:
                    save(p/f'event_b{b}.json',dict(names=hits,reward=reward,model_sha256=digest(snap)))
            if b in (1,10,limit) or b%25==0 or hits:
                status='complete' if b==HORIZON else 'paused' if b==limit else 'running'
                if status=='complete':
                    counts=[dict(goal=g,trend=t,height=h,n=int(n)) for (g,t,h),n in sorted(st['counts'].items())]
                    ensure(sum(x['n'] for x in counts)==HORIZON*200,'score coverage')
                    save(p/'accounting.json',dict(offset=st['offset'],counts=counts))
                publish(p,st,status)
                print(ARM,s,b,status,round(float(np.mean(y)),3),hits,flush=True)
        if len(y)==HORIZON:
            verified(s,True)
            print('DONE',ARM,s,round(float(np.mean(y)),4),flush=True)
        save(p/f'time_{first}_{len(y)}.json',dict(start=first,stop=len(y),seconds=time.monotonic()-timer))
    finally:
        for e in st['envs']:
            e.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument('--stop',type=int,default=HORIZON)
    opts=parser.parse_args()
    ensure(len(set(opts.seeds))==len(opts.seeds),'duplicate seeds')
    for seed in opts.seeds:
        run(seed,opts.stop)
