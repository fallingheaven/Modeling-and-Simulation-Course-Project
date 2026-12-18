"""Separate controlled probes. Uses the legacy DDQN online loop and native evaluation."""
import argparse
from collections import Counter
import time
from pathlib import Path

import d3rlpy
import numpy as np
import torch
from d3rlpy.algos.qlearning.torch.dqn_impl import DQNLoss
from d3rlpy.logging import NoopAdapterFactory

from dataset_utils import (TransitionCorpus,build_transition_dataset,transition_corpus_sha256)
from experiment_state import load_checkpoint
from improvement_data import (ROOT, OUT, SEEDS, checked_offline, data_for, dest)
from mountaincar_jev_score import (CACHE_SHA,ScoreTraining,batch,clipped,score_array)
from prompt_pair import corpus,digest,ensure,read,rows,save
from run_step5_boundary import (DEVICE,enforce_environment,initial_state,new_buffer,reload_offline,
                                rng_signature,verify_model)
from run_step5_controls import weights_hash
from run_step5_short import block,publish,snapshot
from train import ExperimentConfig,double_dqn_config,evaluate_online,make_env_pair,seed_everything
from train_improvements import add_loss,imitation,native,MARKS
from train_teacher14 import events

MORE=tuple(range(42074,42079))
EXTENDED=('A','D','BC','Dperm','BCperm')
HEAD={'HeadA':'A','HeadD':'D','HeadBC':'BC','Raw':None}
TEACHER=('JSdemo','JSD','JSBC')
ARMS=(*EXTENDED,'Rperm',*HEAD,*TEACHER,'JSeq','JSoff','JSon')
OBJECTIVES={'D':'margin','BC':'bc','Dperm':'perm_margin','BCperm':'perm_bc',
            'Rperm':'perm_margin','JSD':'margin','JSBC':'bc'}
OUTX=OUT/'extra'
FILES=('train_improvements.py','improvement_data.py','mountaincar_jev_score.py',
       'prompt_pair.py','run_step5_boundary.py','run_step5_short.py','run_step5_controls.py')


def allowed(arm,seed):
    return (arm in ARMS and ((seed in MORE and arm in EXTENDED) or
                             (seed in SEEDS and arm not in ('A','D','BC'))))


def local(arm,seed):
    ensure(allowed(arm,seed),'would duplicate a main run or unplanned combination')
    return OUTX/f'{arm}_{seed}'


def length(arm):
    return 270 if arm=='Rperm' else 290


def data_source(arm):
    if arm in TEACHER:
        return corpus(batch(0))
    if arm=='JSeq':
        return clipped()
    if arm=='Rperm':
        return data_for('R')
    d=data_for('A')
    if arm=='JSoff':
        d=TransitionCorpus(**dict(vars(d),rewards=score_array()))
    return d


def permuted(impl,kind,counter):
    """Maintain TD targets and the label histogram in every batch. Only the extra labels move."""
    original=impl.compute_loss
    def loss(x,target):
        labels=torch.roll(x.actions,1,0)
        q=impl._q_func_forwarder.compute_expected_q(x.observations)
        value=imitation(q,labels,kind)
        if kind=='margin':
            value=value+original(x,target).loss
        with torch.no_grad():
            counter.add_((labels!=x.actions).sum())
        return DQNLoss(loss=value)
    impl.compute_loss=loss


def prepare(arm,seed):
    total=length(arm)
    storage=local(arm,seed)/'offline'
    n=300-total
    cfg=ExperimentConfig(method='llm-author-shift',pretrain_steps=3000,seed=seed,
        pretrain_episodes=n,device='cuda',online_target_update_interval=200)
    data=data_source(arm)
    words=OBJECTIVES.get(arm,'td')
    fp=dict(**enforce_environment(cfg),runner=digest(Path(__file__)),
            dependencies={p:digest(ROOT/p) for p in FILES},arm=arm,seed=seed,
            corpus=transition_corpus_sha256(data),objective=words,fmt='author_shift',
            transitions=data.transition_count,cache=CACHE_SHA if arm.startswith('JS') else None)
    ret=[float(-n) for n in data.episode_lengths] if arm not in HEAD else []
    if arm in HEAD or arm=='JSon':
        parent='A' if arm=='JSon' else HEAD[arm]
        if parent:
            path,ref=checked_offline(parent,seed)
            ensure(ref['fingerprint']['corpus']==fp['corpus'],'source dataset')
        else:
            path=None
        fp.update(parent=parent,source_sha256=digest(path) if path else None)
        return path,ret,fp,cfg
    path=storage/'model_3000.d3'
    p=storage/'provenance.json'
    if p.exists():
        meta=read(p)
        ensure(meta['fingerprint']==fp and digest(path)==meta['models']['3000'],'offline provenance')
        return path,ret,fp,cfg
    storage.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    ds=build_transition_dataset(data,'author_shift')
    ensure(ds.transition_count==data.transition_count and ds.dataset_info.action_size==3,'corpus')
    for key,name in [('observations','next_observations'),('actions','actions'),('rewards','rewards')]:
        np.testing.assert_array_equal(np.concatenate([getattr(ep,key) for ep in ds.episodes]).reshape(-1),
                                      getattr(data,name).reshape(-1))
    seed_everything(seed)
    agent=double_dqn_config(cfg,200).create(device=DEVICE)
    agent.create_impl(ds.sample_transition().observation_signature.shape[0],3)
    changed=torch.zeros((),device=DEVICE,dtype=torch.long)
    if words.startswith('perm_'):
        permuted(agent.impl,words[5:],changed)
    else:
        add_loss(agent.impl,words)
    marks={}
    def callback(model,epoch,step):
        if step in (200,1000,3000):
            file=storage/f'model_{step}.d3'
            snapshot(file,model)
            verify_model(model,initial_state(file),step)
            marks[str(step)]=digest(file)
    loss=agent.fit(ds,n_steps=3000,n_steps_per_epoch=200,epoch_callback=callback,
                   logger_adapter=NoopAdapterFactory(),show_progress=False)
    metrics=[float(v['loss']) for _,v in loss]
    ensure(len(marks)==3 and np.all(np.isfinite(metrics)) and len(metrics)==15,'off-policy learning')
    save(p,dict(fingerprint=fp,models=marks,returns=ret,seed=seed,seconds=time.monotonic()-start,
                losses=metrics,changed=int(changed.item()),examples=3000*cfg.batch_size))
    return path,ret,fp,cfg


def fresh_or_resume(arm,seed):
    path,ret,fp,cfg=prepare(arm,seed)
    target=length(arm)
    folder=local(arm,seed)/'run'
    spec=dict(arm=arm,seed=seed,online_seed=seed+10000,online_blocks=target,target_update_interval=200)
    cfg.seed=spec['online_seed']
    fp['initial_sha256']=digest(path) if path else None
    if (folder/'checkpoint.pkl').is_file():
        state=load_checkpoint(folder/'checkpoint.pkl',spec,fp)
        native(state['model'],200)
        return folder,state,cfg
    (folder/'models').mkdir(parents=True,exist_ok=True)
    seed_everything(cfg.seed)
    envs=make_env_pair(cfg,cfg.seed)
    envs[0].action_space.seed(cfg.seed)
    start=rng_signature(envs)
    model=double_dqn_config(cfg,200).create(device=DEVICE)
    model.build_with_env(envs[0])
    net=model.impl.modules.q_funcs[0]
    blank=weights_hash(net._fc)
    if arm in HEAD:
        modules=model.impl.modules
        if path:
            parent=initial_state(path)['q_funcs']
            prefix='0._encoder.'
            net.encoder.load_state_dict({k[len(prefix):]:v for k,v in parent.items() if k.startswith(prefix)})
        modules.targ_q_funcs.load_state_dict(modules.q_funcs.state_dict())
        ensure(not modules.optim.state and model.grad_step==0 and weights_hash(net._fc)==blank
               and weights_hash(modules.targ_q_funcs[0])==weights_hash(net),'fresh head check')
    else:
        reload_offline(model,path)
    native(model,200)
    seed_everything(cfg.seed)
    ensure(rng_signature(envs)==start,'changed RNG')
    replay=new_buffer(envs[0],cfg)
    ready=rng_signature(envs)
    ensure(replay.transition_count==0,'online replay')
    if seed in SEEDS:
        meta=read(dest('A',seed)/'provenance.json')
        ensure(meta['start_rng']==start and meta['ready_rng']==ready,'A RNG')
    elif arm!='A':
        meta=read(local('A',seed)/'run/provenance.json')
        ensure(meta['start_rng']==start and meta['ready_rng']==ready,'new A RNG')
    if arm in HEAD and arm!='Raw':
        ensure(blank==read(local('Raw',seed)/'run/provenance.json')['head_sha256'],'unmatched head')
    p=folder/'models/b0.d3'
    snapshot(p,model)
    save(folder/'provenance.json',dict(config=spec,fingerprint=fp,start_step=model.grad_step,start_rng=start,
        ready_rng=ready,initial_returns=ret,start_model_sha256=digest(p),buffer_count=replay.transition_count,
        head_sha256=weights_hash(net._fc),encoder_sha256=weights_hash(net.encoder)))
    state=dict(config=spec,fingerprint=fp,model=model,envs=envs,buffer=replay,initial_returns=ret,
               rewards=[],counts=Counter(),offset=None)
    publish(folder,state,'running')
    return folder,state,cfg


def finished(arm,seed,deep=True):
    p=local(arm,seed)/'run'
    r=read(p/'progress.json')
    n=length(arm)
    ensure(r['status']=='complete' and r['arm']==arm and r['seed']==seed and r['completed']==n
           and r['online_seed']==seed+10000 and r['online_blocks']==n,'identity or completion')
    for name,k in [('curve.csv','curve'),('checkpoint.pkl','checkpoint'),(f'models/b{n}.d3','model')]:
        if deep or k=='curve':
            ensure(digest(p/name)==r[k+'_sha256'],'data integrity '+str(p/name))
    d=rows(p/'curve.csv')
    ensure([x['phase'] for x in d]==['prefix']*(0 if arm in HEAD else 300-n)+['online']*n and
           sum(float(x['reward']) for x in d)==r['score'],'raw prefix')
    values=[float(x['reward']) for x in d[-n:]]
    ensure(all(-200<=v<=-1 and v==round(v) for v in values),'native evaluation')
    return values


def score_block(state,cfg):
    env,ev=state['envs']
    view=ScoreTraining(env)
    agent=state['model']
    agent.fit_online(env=view,buffer=state['buffer'],n_steps=200,
        explorer=d3rlpy.algos.ConstantEpsilonGreedy(cfg.epsilon),
        logger_adapter=NoopAdapterFactory(),show_progress=False)
    ensure(view.total==200,'training reward count')
    state['counts'].update(view.count)
    # The author evaluates on the same underlying environment, without the reward view.
    return evaluate_online(agent,env,ev,cfg)


def run(arm,seed,stop=None,only_offline=False):
    n=length(arm)
    path=local(arm,seed)/'run/progress.json'
    if path.exists() and read(path)['status']=='complete':
        finished(arm,seed)
        print('REUSE',arm,seed,flush=True)
        return
    if only_offline:
        prepare(arm,seed)
        return
    folder,state,cfg=fresh_or_resume(arm,seed)
    timer=time.monotonic()
    try:
        rewards=state['rewards']
        start=len(rewards)
        limit=stop or n
        ensure(0<limit<=n,'stop')
        model=state['model']
        initial=0 if arm in HEAD else 3000
        for i in range(start+1,limit+1):
            reward=(score_block(state,cfg) if arm=='JSon' else
                    block(model,state['envs'],state['buffer'],cfg))
            ensure(-200<=reward<=-1 and int(reward)==reward,'evaluation contaminated by training reward')
            rewards.append(float(reward))
            hit=[key for key,value in events(rewards).items() if value==i]
            if i==1:
                ensure(model.grad_step==initial,'first block updates')
            if i==2:
                state['offset']=initial+400-model.grad_step
                ensure(256<=state['offset']<=260,'unexpected sampling start')
            if i>=2:
                ensure(model.grad_step==initial+200*i-state['offset'],'wrong update count')
            if i in MARKS or hit:
                pre=rng_signature(state['envs'])
                snap=folder/f'models/b{i}.d3'
                snapshot(snap,model)
                ensure(pre==rng_signature(state['envs']),'snapshot RNG')
                if hit:
                    save(folder/f'event_b{i}.json',dict(names=hit,reward=reward,model_sha256=digest(snap)))
            if i in (1,10,limit) or i%25==0 or hit:
                status='complete' if i==n else 'paused' if i==limit else 'running'
                if i==n:
                    counts=[dict(goal=g,trend=d,height=h,n=int(c)) for (g,d,h),c in sorted(state['counts'].items())]
                    ensure(sum(state['counts'].values())==(n*200 if arm=='JSon' else 0),'score coverage')
                    save(folder/'accounting.json',dict(counts=counts,offset=state['offset']))
                publish(folder,state,status)
                print(arm,seed,i,status,round(np.mean(rewards),3),hit,flush=True)
        if len(rewards)==n:
            if read(path)['status']!='complete':
                publish(folder,state,'complete')
            finished(arm,seed)
        save(folder/f'time_{start}_{len(rewards)}.json',dict(start=start,stop=len(rewards),seconds=time.monotonic()-timer))
    finally:
        for env in state['envs']:
            env.close()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',choices=ARMS)
    cli.add_argument('seed',type=int,choices=SEEDS+MORE)
    cli.add_argument('--stop',type=int)
    cli.add_argument('--offline',action='store_true')
    a=cli.parse_args()
    run(a.arm,a.seed,a.stop,a.offline)
