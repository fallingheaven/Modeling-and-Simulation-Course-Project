"""Single-factor teacher comparison on the existing d3rlpy CUDA stack.

The full 7B baseline is always read-only. New runs share its offline and online
update functions. If needed, the extension starts from each exact 290 checkpoint.
"""
import argparse
import time

import numpy as np

from dataset_utils import transition_corpus_sha256
from experiment_state import load_checkpoint
from prompt_pair import ROOT, SEEDS, digest, ensure, read, rows, save
from run_step5_boundary import (DEVICE,enforce_environment,initial_state,new_buffer,
                                reload_offline,rng_signature,verify_model)
from run_step5_short import OFFSET,block,publish,snapshot
from teacher14_common import (A_DATA,A_PROTOCOL,BLOCKS,DATA,LONG,folder,inputs,trained,weights)
from train import ExperimentConfig,double_dqn_config,make_env_pair,seed_everything
from train_prompt_pair import pretrain


def configuration(arm,seed,total):
    return dict(arm=arm,seed=seed,online_seed=seed+OFFSET,online_blocks=total,
                target_update_interval=200,transition_limit=0)


def finished(arm,seed,total):
    dest=trained(arm,seed,f"b{total}")
    spec=configuration(arm,seed,total)
    status=read(dest/"progress.json")
    meta=read(dest/"provenance.json")
    ensure(meta["config"]==spec and all(status[k]==v for k,v in spec.items())
           and status["status"]=="complete" and status["completed"]==total
           and status["grad_step"]==3000+total*200-258,"incorrect final status")
    for f,k in (("curve.csv","curve"),("checkpoint.pkl","checkpoint"),(f"models/b{total}.d3","model")):
        ensure(digest(dest/f)==status[k+"_sha256"],"damaged "+str(dest/f))
    data=rows(dest/"curve.csv")
    ensure([r["phase"] for r in data]==["prefix"]*10+["online"]*total,"bad evaluation count")
    online=[float(r["reward"]) for r in data[10:]]
    ensure(all(-200<=r<=-1 for r in online) and sum(float(r["reward"]) for r in data)==status["score"],
           "reward accounting")
    return online


def all_floor():
    return all(max(finished(a,s,290))==-200 for a in ("A","C") for s in SEEDS)


def events(scores):
    """One snapshot per first crossing. Evaluation and updates remain unchanged."""
    good = next((b for b,r in enumerate(scores,1) if r > -200),None)
    stable = next((b for b in range(10,len(scores)+1) if sum(scores[b-10:b]) >= -1700),None)
    return {name:b for name,b in (("above_floor",good),("rolling_170",stable)) if b is not None}


def keep_event(dest,state,i):
    names = [key for key,b in events(state["rewards"]).items() if b==i]
    if not names:
        return
    path = dest/f"models/b{i}.d3"
    before = rng_signature(state["envs"])
    if i not in BLOCKS and i not in LONG:
        snapshot(path,state["model"])
    ensure(before==rng_signature(state["envs"]),"event snapshot altered RNG")
    save(dest/f"event_b{i}.json",dict(names=names,block=i,reward=state["rewards"][-1],
         grad_step=state["model"].grad_step,model_sha256=digest(path)))


def settings(arm,seed):
    ensure(digest(A_DATA/"protocol.json")==A_PROTOCOL,"baseline changed")
    cfg=ExperimentConfig(method="llm-author-shift",pretrain_steps=3000,seed=seed,pretrain_episodes=10,
                         device="cuda",online_target_update_interval=200)
    env=enforce_environment(cfg)
    data=inputs(arm)
    if arm=="Aeq":
        ensure(data.transition_count<2000 and data.episode_lengths==read(DATA/"C0.json")["lengths"],
               "redundant matched model")
    ensure(cfg.batch_size==256 and cfg.gamma==.99 and cfg.learning_rate==5e-5 and cfg.epsilon==.1
           and cfg.max_episode_len==200 and cfg.buffer_size==100000,"training config")
    deps=("teacher14_common.py","train_prompt_pair.py","prompt_pair.py","run_step5_boundary.py","run_step5_short.py")
    fp=dict(**env,corpus=transition_corpus_sha256(data),transition_format="author_shift",arm=arm,
            protocol=digest(DATA/"protocol.json"),baseline=A_PROTOCOL,runner=digest(ROOT/"train_teacher14.py"),
            collection=digest(DATA/"C0.npz"),old_collection=digest(A_DATA/"A0.npz"),
            dependencies={p:digest(ROOT/p) for p in deps})
    return data,cfg,fp


def start(arm,seed,total):
    ensure(arm!="A" or total==1000,"the full A baseline must never be retrained")
    data,cfg,fp=settings(arm,seed)
    root=folder(arm,seed)
    offline=trained(arm,seed,"offline")
    if arm=="A":
        initial=offline/"model_3000.d3"
        om=read(offline/"provenance.json")
        ensure(om["models"]["3000"]==digest(initial) and om["fingerprint"]["corpus"]==fp["corpus"]
               and om["fingerprint"]["protocol"]==A_PROTOCOL,"A offline source")
        returns=om["returns"]
    else:
        if total==1000:
            ensure((offline/"provenance.json").exists(),"missing offline record for continuation")
        t=time.monotonic()
        initial,returns=pretrain(root,data,cfg,fp)
        if not (root/"offline_seconds.json").exists():
            save(root/"offline_seconds.json",dict(seconds=time.monotonic()-t))
    np.testing.assert_array_equal(returns,-np.array(data.episode_lengths))
    fp.update(initial_sha256=digest(initial),offline_sha256=digest(offline/"provenance.json"))
    spec=configuration(arm,seed,total)
    cfg.seed=spec["online_seed"]
    dest=trained(arm,seed,f"b{total}")
    if total==1000:
        ensure(arm in ("A","C") and all_floor(),"continuation not warranted")
        prior=trained(arm,seed,"b290")
        prior_meta=read(prior/"provenance.json")
        prior_fp=prior_meta["fingerprint"]
        ensure(prior_fp["initial_sha256"]==fp["initial_sha256"] and
               prior_fp["offline_sha256"]==fp["offline_sha256"],"wrong parent")
        fp["parent"]=digest(prior/"checkpoint.pkl")
    if (dest/"checkpoint.pkl").exists():
        return dest,load_checkpoint(dest/"checkpoint.pkl",spec,fp),cfg
    (dest/"models").mkdir(parents=True,exist_ok=True)
    if total==290:
        seed_everything(cfg.seed)
        envs=make_env_pair(cfg,cfg.seed)
        envs[0].action_space.seed(cfg.seed)
        rng=rng_signature(envs)
        model=double_dqn_config(cfg,200).create(device=DEVICE)
        model.build_with_env(envs[0])
        reload_offline(model,initial)
        seed_everything(cfg.seed)
        ensure(rng_signature(envs)==rng,"model restore consumed randomness")
        replay=new_buffer(envs[0],cfg)
        base=read(trained("A",seed,"b290")/"provenance.json")
        ensure(replay.transition_count==0 and rng==base["start_rng"] and rng_signature(envs)==base["ready_rng"],
               "A/C online RNG mismatch")
        state=dict(model=model,envs=envs,buffer=replay,initial_returns=returns,rewards=[])
    else:
        state=load_checkpoint(prior/"checkpoint.pkl",prior_meta["config"],prior_fp)
        model,envs,replay=state["model"],state["envs"],state["buffer"]
        verify_model(model,initial_state(weights(arm,seed,290)),60742)
        ensure(state["rewards"]==finished(arm,seed,290) and replay.transition_count>0,"lost online history")
        rng=rng_signature(envs)
    state.update(config=spec,fingerprint=fp)
    ensure(model.impl.device==DEVICE and model.config.target_update_interval==200,"wrong device or target")
    init_file=dest/f"models/b{len(state['rewards'])}.d3"
    snapshot(init_file,model)
    save(dest/"provenance.json",dict(config=spec,fingerprint=fp,start_step=model.grad_step,
        start_rng=rng,ready_rng=rng_signature(envs),buffer_count=replay.transition_count,
        start_model_sha256=digest(init_file),initial_returns=returns))
    publish(dest,state,"running")
    return dest,state,cfg


def run(arm,seed,total,stop=None):
    dest,state,cfg=start(arm,seed,total)
    t=time.monotonic()
    try:
        scores=state["rewards"]
        target=stop or total
        ensure(0<target<=total,"invalid stopping block")
        if len(scores)==total:
            if read(dest/"progress.json")["status"]!="complete":
                publish(dest,state,"complete")
            finished(arm,seed,total)
            print("verified",arm,seed,total,flush=True)
            return
        ensure(len(scores)<=target,"stop behind checkpoint")
        for i in range(len(scores)+1,target+1):
            r=block(state["model"],state["envs"],state["buffer"],cfg)
            ensure(-200<=r<=-1,"return out of range")
            scores.append(float(r))
            if i in BLOCKS or i in LONG:
                snapshot(dest/f"models/b{i}.d3",state["model"])
            if r > -200 or (i>=10 and sum(scores[-10:])>=-1700):
                keep_event(dest,state,i)
            if i in (1,10,target) or i%50==0:
                ensure(state["model"].grad_step==3000+max(i*200-258,0),"update count")
                status="complete" if i==total else ("paused" if i==target else "running")
                publish(dest,state,status)
                print(arm,seed,i,status,sum(scores),round(time.monotonic()-t,2),flush=True)
        if target==total:
            finished(arm,seed,total)
    finally:
        for env in state["envs"]:
            env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("C","Aeq","A"))
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--total",type=int,choices=(290,1000),default=290)
    parser.add_argument("--stop",type=int)
    args=parser.parse_args()
    run(args.arm,args.seed,args.total,args.stop)
