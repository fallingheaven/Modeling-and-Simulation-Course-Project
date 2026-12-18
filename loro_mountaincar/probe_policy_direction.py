"""Exploratory matched-position queries. No environment calls, no training."""
import argparse
from pathlib import Path
from statistics import mean
import warnings

import numpy as np
import torch

from improvement_data import ROOT, OUT
from prompt_pair import digest, ensure, read, rows, save, save_arrays
from replay_mechanism import conditions, marks, track_path
from reset_adam import BASE
from run_step5_boundary import DEVICE, enforce_environment
from summarize_mechanism import PARTS, grouped, table
from train import ExperimentConfig, load_pretrained_ddqn

BANK=ROOT/"results/step5_gpu251/features/bank.csv"
TO=BASE/"direction"
KEYS=("switch","both_along","both_opposed","same_left","same_coast","same_right","neg_left","pos_right")


def bank():
    registry=read(OUT/"features/audit.json")
    ensure(registry["complete"] and digest(BANK)==registry["feature_bank"],"state bank")
    t=[r for r in rows(BANK) if r["split"]=="test" and float(r["velocity"])!=0.]
    x=np.asarray([(float(r["position"]),abs(float(r["velocity"]))) for r in t],dtype=np.float32)
    low=(x[:,0]>=-.6)&(x[:,0]<=-.4)
    ensure(len(t)==5028 and low.sum()==2077 and len(set(r["episode_seed"] for r in t))==80,
           "held-out states")
    pair=np.stack([x.copy(),x.copy()])
    pair[0,:,1]*=-1.
    ensure((pair[0,:,0]==pair[1,:,0]).all() and (pair[0,:,1]==-pair[1,:,1]).all(),"paired")
    return pair,low


@torch.no_grad()
def ask(path,x):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=FutureWarning,message="You are using .*torch.load.*")
        model=load_pretrained_ddqn(path,DEVICE)
    ensure(model.impl.device==DEVICE and model.config.gamma==.99,"device")
    # Equal batch shape for the two signs, changing only v, not the training data.
    actions=np.stack([model.predict(z) for z in x])
    ensure(actions.shape==x.shape[:2] and np.isin(actions,[0,1,2]).all(),"predictions")
    return actions.astype(np.uint8)


def scores(pair):
    m,p=pair
    switch=m!=p
    a=dict(switch=switch,both_along=(m==0)&(p==2),both_opposed=(m==2)&(p==0),
           same_left=(m==0)&(p==0),same_coast=(m==1)&(p==1),same_right=(m==2)&(p==2),
           neg_left=m==0,pos_right=p==2)
    ensure(np.all((switch.astype(int)+a["same_left"]+a["same_right"]+a["same_coast"])==1),"partition")
    return {k:100*float(a[k].mean()) for k in KEYS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    opt=p.parse_args()
    x,low=bank()
    manifest=read(BASE/"audit.json")
    ensure(manifest["complete"] and manifest["unique"]==911,"finish trajectory audit first")
    meta=dict(bank=digest(BANK),design=digest(BASE/"direction.zh-CN.md"),code=digest(Path(__file__)),
              rollouts=digest(BASE/"audit.json"))
    npz=TO/"predictions.npz"
    if npz.exists():
        stamp=read(TO/"sources.json")
        ensure(stamp==dict(**meta,arrays=digest(npz)),"stale query archive")
        with np.load(npz,allow_pickle=False) as f:
            predictions=f["actions"]
    else:
        ensure(not opt.verify,"missing predictions")
        enforce_environment(ExperimentConfig(device="cuda"))
        out=[]
        for key,val in manifest["tracks"].items():
            tag=(BASE/key).with_suffix(".json")
            ensure(val["tag"]==digest(tag),"track identity")
            record=read(tag)
            path=ROOT/record["model"]
            ensure(digest(path)==record["sha256"],"model at query")
            out.append(ask(path,x))
            if len(out)%100==0:
                print("QUERIED",len(out),flush=True)
        predictions=np.stack(out)
        save_arrays(npz,actions=predictions)
        save(TO/"sources.json",dict(**meta,arrays=digest(npz)))
    ensure(predictions.shape==(911,2,5028) and np.isin(predictions,[0,1,2]).all(),"shape")
    ids={value:i for i,value in enumerate(manifest["tracks"])}
    result=[]
    for k in PARTS:
        for a,s in conditions(k):
            for b in marks(k,a,s):
                name=track_path(k,a,s,b).relative_to(BASE).as_posix()
                j=ids[name]
                for region,action in (("test",predictions[j]),("start_x",predictions[j][:,low])):
                    result.append(dict(kind=k,arm=a,seed=s,block=b,region=region,array_row=j,
                                      n=action.shape[1],**scores(action)))
    groups=[]
    for key,rr in grouped(result,("kind","arm","block","region")):
        groups.append(dict(**key,n_seeds=len(rr),n_states=rr[0]["n"],
                      **{k:mean(r[k] for r in rr) for k in KEYS}))
    audit=dict(**meta,arrays=digest(npz),by_seed=table(TO/"by_seed.csv",result,opt.verify),
               groups=table(TO/"groups.csv",groups,opt.verify),models=len(ids),pairs_per_model=x.shape[1])
    if opt.verify:
        ensure(audit==read(TO/"audit.json"),"direction audit")
    else:
        save(TO/"audit.json",audit)
    print("OK",len(result),len(groups))


if __name__=="__main__":
    main()
