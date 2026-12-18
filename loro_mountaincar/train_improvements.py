"""Isolated DDQN pretraining losses plus native, resumable online runs."""
import argparse
import time
import numpy as np
import torch
from torch.nn import functional as F
from d3rlpy.algos.qlearning.torch.dqn_impl import DQNLoss,DoubleDQNImpl
from d3rlpy.logging import NoopAdapterFactory

from dataset_utils import build_transition_dataset, episode_returns, transition_corpus_sha256
from experiment_state import load_checkpoint
from prompt_pair import ROOT, SEEDS, digest, ensure, read, save
from run_step5_boundary import (DEVICE, enforce_environment, initial_state, new_buffer,
                                reload_offline, rng_signature, verify_model)
from run_step5_short import block, publish, snapshot
from train import ExperimentConfig, double_dqn_config, make_env_pair, seed_everything
from improvement_data import (ARMS, OUT, old, checked_offline, code, complete, data_for,
                              dest, horizon, offline)

MARKS=(0,1,2,3,5,10,20,50,100,150,200,250,270,290,350,400,500,600,700,800,900,1000)


def imitation(q,a,objective):
    a=a.long().reshape(-1)
    if objective=='bc':
        return F.cross_entropy(q,a)
    ensure(objective=='margin','unknown loss')
    indicator=torch.zeros_like(q).scatter_(1,a[:,None],1.)
    best=(q+0.8*(1.-indicator)).max(1).values
    return (best-q.gather(1,a[:,None]).squeeze(1)).mean()


def add_loss(impl,objective):
    ensure(type(impl) is DoubleDQNImpl and len(impl.q_function)==1,'unexpected DDQN')
    if objective=='td':
        return
    original=impl.compute_loss
    def compute(batch,q_tpn):
        q=impl._q_func_forwarder.compute_expected_q(batch.observations)
        loss=imitation(q,batch.actions,objective)
        if objective=='margin':
            loss=original(batch,q_tpn).loss+loss
        return DQNLoss(loss=loss)
    # Change only this training instance. No instance hook is saved in a .d3.
    impl.compute_loss=compute


def settings(arm,seed):
    c=code(arm)
    data=data_for(arm)
    n=len(data.episode_lengths)
    ensure(n==300-horizon(arm),'prefix length')
    cfg=ExperimentConfig(method='llm-author-shift',pretrain_steps=3000,seed=seed,
                         pretrain_episodes=n,device='cuda',online_target_update_interval=c['interval'])
    ensure((cfg.max_episode_len,cfg.batch_size,cfg.gamma,cfg.epsilon,cfg.learning_rate,cfg.buffer_size)
           ==(200,256,.99,.1,5e-5,100000),'hyperparameters')
    fp=dict(**enforce_environment(cfg),corpus=transition_corpus_sha256(data),method=c,
            runner=digest(ROOT/'train_improvements.py'),
            dependencies={p:digest(ROOT/p) for p in ('improvement_data.py','prompt_pair.py',
                          'run_step5_boundary.py','run_step5_short.py')})
    return data,cfg,fp


def prepare_offline(arm,data,cfg,fp):
    seed=cfg.seed
    folder=offline(arm,seed)
    meta=folder/'provenance.json'
    if meta.exists() or old(arm,seed) or arm=='T':
        path,m=checked_offline(arm,seed)
        prev=m['fingerprint']
        ensure(prev.get('corpus',prev.get('transition_corpus_sha256'))==fp['corpus'],'wrong training data')
        ensure(prev['files']==fp['files'] and prev['versions']==fp['versions'],'different stack')
        if not old(arm,seed) and arm!='T':
            ensure(prev==fp,'unexpected previous offline inputs')
        return path,m['returns']
    folder.mkdir(parents=True,exist_ok=True)
    timer=time.monotonic()
    fmt=fp['method']['fmt']
    ds=build_transition_dataset(data,fmt)
    ret=[float(r) for r in episode_returns(ds)]
    np.testing.assert_array_equal(ret,-np.array(data.episode_lengths))
    ensure(ds.transition_count==len(data.actions),'dataset size')
    arr=data.observations if fmt=='standard' else data.next_observations
    np.testing.assert_array_equal(np.concatenate([e.observations for e in ds.episodes]),arr)
    np.testing.assert_array_equal(np.concatenate([e.actions.flatten() for e in ds.episodes]),data.actions)
    seed_everything(seed)
    model=double_dqn_config(cfg,200).create(device=DEVICE)
    # Equivalent to fitter's first sample + create_impl, including the RNG draw.
    shape=ds.sample_transition().observation_signature.shape[0]
    ensure(tuple(shape)==(2,) and ds.dataset_info.action_size<=3,'environment shape')
    model.create_impl(shape,3)
    add_loss(model.impl,fp['method']['objective'])
    files={}
    def snap(agent,epoch,step):
        if step in (200,1000,3000):
            p=folder/f'model_{step}.d3'
            snapshot(p,agent)
            verify_model(agent,initial_state(p),step)
            files[str(step)]=digest(p)
    losses=model.fit(ds,n_steps=3000,n_steps_per_epoch=200,epoch_callback=snap,
                      logger_adapter=NoopAdapterFactory(),show_progress=False)
    metrics=[dict(epoch=int(i),loss=float(r['loss'])) for i,r in losses]
    ensure(len(files)==3 and len(metrics)==15 and all(np.isfinite(m['loss']) for m in metrics),'offline fit')
    save(meta,dict(seed=seed,fingerprint=fp,models=files,returns=ret,updates=3000,
         seconds=time.monotonic()-timer,transitions=len(data.actions),metrics=metrics))
    return folder/'model_3000.d3',ret


def native(model,interval):
    ensure(type(model.impl) is DoubleDQNImpl and 'compute_loss' not in vars(model.impl) and
           model.impl.device==DEVICE and model.config.target_update_interval==interval and
           model.impl._target_update_interval==interval,'online learner is not plain DDQN')


def start(arm,seed,total,data,cfg,fp,path,returns):
    cfg.seed=seed+10000
    spec=dict(arm=arm,seed=seed,online_seed=cfg.seed,online_blocks=total,
              target_update_interval=code(arm)['interval'])
    out=dest(arm,seed,total)
    fp=dict(fp,initial_sha256=digest(path),offline_sha256=digest(path.parent/'provenance.json'))
    extending=total>horizon(arm)
    if extending:
        prior=dest(arm,seed)
        meta=read(prior/'provenance.json')
        scores=complete(arm,seed)
        ensure(meta['fingerprint']['initial_sha256']==fp['initial_sha256'],'wrong parent')
        fp['parent']=digest(prior/'checkpoint.pkl')
    if (out/'checkpoint.pkl').exists():
        state=load_checkpoint(out/'checkpoint.pkl',spec,fp)
        native(state['model'],spec['target_update_interval'])
        return out,state
    (out/'models').mkdir(parents=True,exist_ok=True)
    if extending:
        state=load_checkpoint(prior/'checkpoint.pkl',meta['config'],meta['fingerprint'])
        verify_model(state['model'],initial_state(prior/f'models/b{len(scores)}.d3'),3000+len(scores)*200-258)
        ensure(state['rewards']==scores and state['buffer'].transition_count>0,'lost first window')
        rng=rng_signature(state['envs'])
    else:
        seed_everything(cfg.seed)
        envs=make_env_pair(cfg,cfg.seed)
        envs[0].action_space.seed(cfg.seed)
        rng=rng_signature(envs)
        model=double_dqn_config(cfg,spec['target_update_interval']).create(device=DEVICE)
        model.build_with_env(envs[0])
        reload_offline(model,path)
        seed_everything(cfg.seed)
        ensure(rng_signature(envs)==rng,'restore changed RNG')
        replay=new_buffer(envs[0],cfg)
        a=read(dest('A',seed)/'provenance.json')
        ensure(replay.transition_count==0 and a['start_rng']==rng and a['ready_rng']==rng_signature(envs),
               'online RNG or buffer')
        state=dict(model=model,envs=envs,buffer=replay,initial_returns=returns,rewards=[])
    state.update(config=spec,fingerprint=fp)
    model=state['model']
    native(model,spec['target_update_interval'])
    first=out/f"models/b{len(state['rewards'])}.d3"
    snapshot(first,model)
    save(out/'provenance.json',dict(config=spec,fingerprint=fp,start_step=model.grad_step,
        start_rng=rng,ready_rng=rng_signature(state['envs']),buffer_count=state['buffer'].transition_count,
        start_model_sha256=digest(first),initial_returns=returns))
    publish(out,state,'running')
    return out,state


def run(arm,seed,extend=False,stop=None,only_offline=False):
    total=1000 if extend else horizon(arm)
    folder=dest(arm,seed,total)
    if old(arm,seed) and not extend or ((folder/'progress.json').exists() and
                                      read(folder/'progress.json')['status']=='complete'):
        complete(arm,seed,total)
        print('REUSE',arm,seed,total,flush=True)
        return
    if extend:
        ensure(arm in ('A','D') and all(max(complete(a,s,deep=False))==-200
               for a in ('A','D') for s in SEEDS),'extension requires floor')
    data,cfg,fp=settings(arm,seed)
    path,ret=prepare_offline(arm,data,cfg,fp)
    if only_offline:
        return
    out,state=start(arm,seed,total,data,cfg,fp,path,ret)
    timer=time.monotonic()
    try:
        r=state['rewards']
        target=stop or total
        ensure(0<target<=total,'invalid stop')
        first=len(r)
        if first==total and read(out/'progress.json')['status']!='complete':
            publish(out,state,'complete')
        above=any(x>-200 for x in r)
        stable=any(sum(r[i-10:i])>=-1700 for i in range(10,len(r)+1))
        for i in range(first+1,target+1):
            val=float(block(state['model'],state['envs'],state['buffer'],cfg))
            ensure(-200<=val<=-1,'invalid evaluation')
            r.append(val)
            event=[]
            if val>-200 and not above:
                above=True
                event.append('above_floor')
            if i>=10 and sum(r[-10:])>=-1700 and not stable:
                stable=True
                event.append('rolling_170')
            if i in MARKS or event:
                before=rng_signature(state['envs'])
                modelpath=out/f'models/b{i}.d3'
                snapshot(modelpath,state['model'])
                ensure(before==rng_signature(state['envs']),'snapshot changed RNG')
                if event:
                    save(out/f'event_b{i}.json',dict(block=i,names=event,reward=val,
                          model_sha256=digest(modelpath)))
            if i in (1,10,target) or i%25==0 or event:
                ensure(state['model'].grad_step==3000+max(0,i*200-258),'wrong update schedule')
                status='complete' if i==total else 'paused' if i==target else 'running'
                publish(out,state,status)
                print(arm,seed,i,status,round(np.mean(r),4),event,flush=True)
        if len(r)==total:
            complete(arm,seed,total)
        save(out/f'time_{first}_{len(r)}.json',dict(start=first,stop=len(r),seconds=time.monotonic()-timer))
    finally:
        for env in state['envs']:
            env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=ARMS)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--stop',type=int)
    p.add_argument('--extend',action='store_true')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    run(a.arm,a.seed,a.extend,a.stop,a.offline)
