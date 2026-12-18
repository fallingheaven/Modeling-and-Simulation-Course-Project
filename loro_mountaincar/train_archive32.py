"""Pre-specified equal-length, label, timing, holdout and transfer checks for 32B."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from d3rlpy.logging import NoopAdapterFactory

from audit_step6_cache import load_corpus
from dataset_utils import TransitionCorpus,build_transition_dataset,transition_corpus_sha256
from experiment_state import load_checkpoint
from improvement_data import ROOT, SEEDS, OUT, STEP6, checked_offline, dest
from prompt_pair import ensure,digest,read,save,rows
from run_step5_boundary import (DEVICE,enforce_environment,initial_state,new_buffer,
                                reload_offline,rng_signature,verify_model)
from run_step5_controls import weights_hash
from run_step5_short import block,publish,snapshot
from train import ExperimentConfig,double_dqn_config,make_env_pair,seed_everything
from train_followups import MORE,permuted
from train_improvements import add_loss,native,MARKS
from train_teacher14 import events

V=OUT/'archive32'
CHECK=('R','RD','RBC')
HEADS=('HeadR','HeadRD','HeadRBC')
SMALL=('R10','R10D','R10BC')
SHIFT=('Rstd','RDstd','RBCstd')
MATCH=('M7','M7D','M7BC')
ARMS=(*CHECK,'RBCperm',*MATCH,*SHIFT,*SMALL,*HEADS)
OBJECTIVE={'RD':'margin','RBC':'bc','RBCperm':'perm_bc','R10D':'margin','R10BC':'bc',
           'M7D':'margin','M7BC':'bc','RDstd':'margin','RBCstd':'bc'}
DEPS=('train_improvements.py','train_followups.py','run_step5_short.py','run_step5_boundary.py',
      'run_step5_controls.py','audit_step6_cache.py','prompt_pair.py','improvement_data.py')


def seeds(arm):
    ensure(arm in ARMS,'invalid archive arm')
    return MORE if arm in CHECK else SEEDS


def height(arm):
    return 290 if arm in SMALL else 270


def reused(arm,s):
    return arm=='R10' and s==SEEDS[0]


def folder(arm,s):
    ensure(s in seeds(arm),'unregistered seed')
    return V/f'{arm}_{s}'


def run_path(arm,s):
    return STEP6/'local/32b_10_3000/r1_main' if reused(arm,s) else folder(arm,s)/'run'


def train_set(arm):
    base=load_corpus('32b',10 if arm in SMALL else 30)
    if arm not in MATCH:
        return base
    seven=load_corpus('7b',30)
    idx=np.arange(6000).reshape(30,200)[:,:100].reshape(-1)
    arrays={k:v[idx] for k,v in vars(seven).items()}
    arrays['terminals'][99::100]=1.
    out=TransitionCorpus(**arrays)
    np.testing.assert_array_equal(out.observations[::100],base.observations[::100])
    np.testing.assert_array_equal(out.terminals,base.terminals)
    np.testing.assert_array_equal(out.rewards,base.rewards)
    return out


def get_cfg(arm,s):
    ensure(s in seeds(arm),'unknown seed')
    cfg=ExperimentConfig(method='llm-author-shift',device='cuda',seed=s,pretrain_steps=3000,
                         pretrain_episodes=300-height(arm),online_target_update_interval=200)
    ensure((cfg.epsilon,cfg.learning_rate,cfg.batch_size,cfg.gamma,cfg.buffer_size,cfg.max_episode_len)
           ==(.1,5e-5,256,.99,100000,200),'hyperparameters')
    d=train_set(arm)
    ensure(d.episode_lengths==[100]*cfg.pretrain_episodes,'exposure')
    fp=dict(**enforce_environment(cfg),arm=arm,seed=s,corpus=transition_corpus_sha256(d),
        objective=OBJECTIVE.get(arm,'td'),fmt='standard' if arm in SHIFT else 'author_shift',
        runner=digest(Path(__file__)),dependencies={k:digest(ROOT/k) for k in DEPS})
    return cfg,d,fp


def pretrain(arm,s,cfg,d,fp):
    if reused(arm,s):
        raise ValueError('Use existing step-6 run')
    if arm in HEADS:
        source,meta=checked_offline(arm[4:],s)
        old=meta['fingerprint']
        ensure(old.get('corpus',old.get('transition_corpus_sha256'))==fp['corpus'],'encoder source')
        return source
    off=folder(arm,s)/'offline'
    meta=off/'provenance.json'
    path=off/'model_3000.d3'
    if meta.exists():
        info=read(meta)
        ensure(info['fingerprint']==fp and digest(path)==info['models']['3000'],'offline identity')
        return path
    off.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    ds=build_transition_dataset(d,fp['fmt'])
    ensure(ds.dataset_info.action_size==3 and ds.transition_count==d.transition_count,'dataset size')
    obs=d.observations if arm in SHIFT else d.next_observations
    np.testing.assert_array_equal(np.concatenate([ep.observations for ep in ds.episodes]),obs)
    np.testing.assert_array_equal(np.concatenate([ep.actions.reshape(-1) for ep in ds.episodes]),d.actions)
    seed_everything(s)
    learner=double_dqn_config(cfg,200).create(device=DEVICE)
    learner.create_impl(ds.sample_transition().observation_signature.shape[0],3)
    count=torch.zeros((),device=DEVICE,dtype=torch.long)
    if arm=='RBCperm':
        permuted(learner.impl,'bc',count)
    else:
        add_loss(learner.impl,fp['objective'])
    files={}
    def save_model(model,epoch,step):
        if step in (200,1000,3000):
            target=off/f'model_{step}.d3'
            snapshot(target,model)
            verify_model(model,initial_state(target),step)
            files[str(step)]=digest(target)
    metrics=learner.fit(ds,n_steps=3000,n_steps_per_epoch=200,epoch_callback=save_model,
                        logger_adapter=NoopAdapterFactory(),show_progress=False)
    losses=[float(x['loss']) for _,x in metrics]
    ensure(len(files)==3 and len(losses)==15 and np.isfinite(losses).all(),'offline learner')
    save(meta,dict(fingerprint=fp,models=files,changed=int(count.item()),examples=3000*cfg.batch_size,
                   losses=losses,elapsed=time.monotonic()-start))
    return path


def init(arm,s):
    cfg,d,fp=get_cfg(arm,s)
    p=pretrain(arm,s,cfg,d,fp)
    fp=dict(fp,initial_sha256=digest(p))
    out=run_path(arm,s)
    cfg.seed=s+10000
    spec=dict(arm=arm,seed=s,online_seed=cfg.seed,online_blocks=height(arm),target_update_interval=200)
    if (out/'checkpoint.pkl').is_file():
        state=load_checkpoint(out/'checkpoint.pkl',spec,fp)
        native(state['model'],200)
        return state,cfg
    seed_everything(cfg.seed)
    e=make_env_pair(cfg,cfg.seed)
    e[0].action_space.seed(cfg.seed)
    start=rng_signature(e)
    model=double_dqn_config(cfg,200).create(device=DEVICE)
    model.build_with_env(e[0])
    mods=model.impl.modules
    net=mods.q_funcs[0]
    fresh_head=weights_hash(net._fc)
    prefix=[]
    if arm in HEADS:
        src=initial_state(p)['q_funcs']
        tag='0._encoder.'
        net.encoder.load_state_dict({k[len(tag):]:v for k,v in src.items() if k.startswith(tag)})
        mods.targ_q_funcs.load_state_dict(mods.q_funcs.state_dict())
        ensure(weights_hash(net._fc)==fresh_head and not mods.optim.state and model.grad_step==0,'non-fresh head')
    else:
        reload_offline(model,p)
        prefix=[-100.]*cfg.pretrain_episodes
    native(model,200)
    seed_everything(cfg.seed)
    ensure(rng_signature(e)==start,'RNG after load')
    replay=new_buffer(e[0],cfg)
    ready=rng_signature(e)
    ensure(replay.transition_count==0,'prefilled replay')
    if s in SEEDS:
        ref=read(dest('R',s)/'provenance.json')
        ensure(ref['start_rng']==start and ref['ready_rng']==ready,'online RNG')
    (out/'models').mkdir(parents=True,exist_ok=True)
    p0=out/'models/b0.d3'
    snapshot(p0,model)
    save(out/'provenance.json',dict(config=spec,fingerprint=fp,initial_returns=prefix,
        start_rng=start,ready_rng=ready,start_step=model.grad_step,buffer_count=0,
        encoder=weights_hash(net.encoder),head=weights_hash(net._fc),start_model_sha256=digest(p0)))
    state=dict(config=spec,fingerprint=fp,model=model,envs=e,buffer=replay,
               rewards=[],initial_returns=prefix,offset=None)
    publish(out,state,'running')
    return state,cfg


def checked(arm,s,deep=True):
    out=run_path(arm,s)
    r=read(out/'progress.json')
    n=height(arm)
    ensure(r['status']=='complete' and r['completed']==r['online_blocks']==n and
           r['seed']==s and r['online_seed']==s+10000 and r['target_update_interval']==200 and
           r['arm']==('32b_10_3000' if reused(arm,s) else arm),'identity')
    for name,key in [('curve.csv','curve'),('checkpoint.pkl','checkpoint'),(f'models/b{n}.d3','model')]:
        if deep or key=='curve':
            ensure(digest(out/name)==r[key+'_sha256'],'archive hash '+str(out/name))
    curve=rows(out/'curve.csv')
    m=0 if arm in HEADS else 300-n
    ensure([x['phase'] for x in curve]==['prefix']*m+['online']*n and
           all(float(x['reward'])==-100 for x in curve[:m]) and
           sum(float(x['reward']) for x in curve)==r['score'],'prefix')
    y=[float(x['reward']) for x in curve[m:]]
    ensure(all(-200<=r<=-1 and r==int(r) for r in y),'native evaluation')
    return y


def run(arm,s,stop=None):
    out=run_path(arm,s)
    n=height(arm)
    if reused(arm,s) or ((out/'progress.json').exists() and read(out/'progress.json')['status']=='complete'):
        checked(arm,s)
        print('REUSE',arm,s,flush=True)
        return
    timer=time.monotonic()
    state,cfg=init(arm,s)
    try:
        y=state['rewards']
        start=len(y)
        total=stop or n
        ensure(0<total<=n,'limit')
        m=state['model']
        pre=0 if arm in HEADS else 3000
        for i in range(start+1,total+1):
            value=float(block(m,state['envs'],state['buffer'],cfg))
            ensure(-200<=value<=-1 and value==int(value),'native return')
            y.append(value)
            if i==1:
                ensure(m.grad_step==pre,'first block')
            if i==2:
                state['offset']=pre+400-m.grad_step
                ensure(256<=state['offset']<=260,'sampling start')
            if i>=2:
                ensure(m.grad_step==pre+200*i-state['offset'],'updates')
            hit=[k for k,v in events(y).items() if v==i]
            if i in MARKS or hit:
                before=rng_signature(state['envs'])
                file=out/f'models/b{i}.d3'
                snapshot(file,m)
                ensure(rng_signature(state['envs'])==before,'randomness changed')
                if hit:
                    save(out/f'event_b{i}.json',dict(names=hit,reward=value,model_sha256=digest(file)))
            if i in (1,10,total) or i%25==0 or hit:
                status='complete' if i==n else 'paused' if i==total else 'running'
                if i==n:
                    save(out/'schedule.json',dict(offset=state['offset'],updates=m.grad_step))
                publish(out,state,status)
                print(arm,s,i,status,round(np.mean(y),4),hit,flush=True)
        if len(y)==n:
            if read(out/'progress.json')['status']!='complete':
                publish(out,state,'complete')
            checked(arm,s)
        save(out/f'time_{start}_{len(y)}.json',dict(first=start,stop=len(y),elapsed=time.monotonic()-timer))
    finally:
        for e in state['envs']:
            e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=ARMS)
    p.add_argument('seed',type=int)
    p.add_argument('--stop',type=int)
    a=p.parse_args()
    run(a.arm,a.seed,a.stop)
