"""Post-hoc inspection of the first transient success, using frozen DDQN snapshots.

Report the selected seed separately. Never pool it into the scheduled evaluation.
"""
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from analyze_teacher14_actions import observations
from prompt_pair import ROOT, SEEDS, digest, ensure, read, rows, save, table
from run_step5_boundary import DEVICE, enforce_environment, initial_state
from teacher14_common import BASE, BLOCKS, PANEL, combined, trained, weights
from train import ExperimentConfig, load_pretrained_ddqn
from verify_teacher14 import check_files

PRIMARY = BASE/"analysis/b290"
OUT = BASE/"first_success"


def run_one(env,model,seed):
    obs,_ = env.reset(seed=seed)
    start = peak = float(obs[0])
    actions,velocities = [],[]
    while True:
        a=int(model.predict(obs[None,:])[0])
        actions.append(a)
        velocities.append(float(obs[1]))
        obs,r,done,trunc,_=env.step(a)
        ensure(r==-1 and len(actions)<=200,"environment")
        peak=max(peak,float(obs[0]))
        if done or trunc:
            break
    a,v=np.array(actions),np.array(velocities)
    counts=np.bincount(a,minlength=3)
    return dict(eval_seed=seed,start=start,peak=peak,success=int(done),reward=-len(a),
                left=counts[0],coast=counts[1],right=counts[2],moving_left=int((v<0).sum()),
                left_when_left=int(((v<0)&(a==0)).sum()),moving_right=int((v>0).sum()),
                right_when_right=int(((v>0)&(a==2)).sum()),switches=int((a[1:]!=a[:-1]).sum()))


@torch.no_grad()
def run():
    enforce_environment(ExperimentConfig(seed=SEEDS[0],device="cuda"))
    check_files(PRIMARY,read(PRIMARY/"verification.json"))
    fixed=pd.read_csv(PRIMARY/"fixed.csv",float_precision="round_trip")
    events=pd.read_csv(PRIMARY/"first_crossings.csv",float_precision="round_trip")
    pairs=events[["arm","seed","block"]].drop_duplicates().to_dict("records")
    ensure(len(pairs)==1 and pairs[0]["arm"]=="C","expected one first crossing")
    arm,s,mark=(pairs[0][k] for k in ("arm","seed","block"))
    earlier=max(b for b in BLOCKS if b<mark)
    later=min(b for b in BLOCKS if b>mark)
    stamps=sorted({earlier,mark,later,290})
    choices=observations()
    held=combined(arm,(1,2))
    lookup=pd.read_csv(BASE/"teachers/lookup_episodes.csv")
    seeds=sorted(lookup.seed.unique().tolist())
    ensure(seeds==list(range(940000,940320)),"second reset set")
    records,points,info=[],[],[]
    env=gym.make("MountainCar-v0")
    try:
        for b in stamps:
            p=weights(arm,s,b)
            ref=events if b==mark else fixed[(fixed.arm==arm)&(fixed.seed==s)&(fixed.block==b)]
            sha=digest(p)
            if b==mark:
                expected=read(trained(arm,s,"b290")/f"event_b{b}.json")["model_sha256"]
            else:
                expected=next(r["sha256"] for r in rows(PRIMARY/"models.csv") if
                              r["arm"]==arm and int(r["seed"])==s and int(r["block"])==b)
            ensure(sha==expected and model_steps(initial_state(p))==3000+b*200-258,"snapshot")
            model=load_pretrained_ddqn(p,DEVICE)
            ensure(model.impl.device==DEVICE,"device")
            batch=pd.DataFrame([run_one(env,model,k) for k in seeds])
            records.extend(batch.assign(arm=arm,seed=s,block=b).to_dict("records"))
            pred=model.predict(choices).reshape(-1)
            left=choices[:,1]<0
            points.extend(dict(arm=arm,seed=s,block=b,state_index=i,x=float(x),v=float(v),action=act)
                          for i,((x,v),act) in enumerate(zip(choices,pred)))
            score=score_labels(held["actions"],model.predict(held["observations"]).reshape(-1))
            row=dict(arm=arm,seed=s,block=b,selected=int(b==mark),goals64=int(ref.success.sum()),
                 reward64=ref.reward.mean(),goals320=int(batch.success.sum()),reward320=batch.reward.mean(),
                 left_rollout=batch.left_when_left.sum()/batch.moving_left.sum(),
                 right_rollout=batch.right_when_right.sum()/batch.moving_right.sum(),
                 switches=batch.switches.mean(),left_panel=int((pred[left]==0).sum()),
                 right_panel=int((pred[~left]==2).sum()),sha256=sha,**score)
            info.append(row)
            print(b,row["goals64"],row["goals320"],row["reward320"],row["left_panel"],row["right_panel"],
                  round(score["agreement"],4),round(score["left_recall"],4),flush=True)
    finally:
        env.close()
    for name,data in (("episodes",records),("choices",points),("summary",info)):
        table(OUT/f"{name}.csv",data)
    save(OUT/"audit.json",dict(first=mark,seed=s,arm=arm,blocks=stamps,panel=digest(PANEL/"votes.csv"),
         snapshots=digest(PRIMARY/"models.csv"),events=digest(PRIMARY/"first_crossings.csv"),
         sources={q:digest(ROOT/q) for q in ("probe_teacher14_crossing.py","analyze_teacher14_actions.py")},
         files={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))}))


if __name__=="__main__":
    run()
