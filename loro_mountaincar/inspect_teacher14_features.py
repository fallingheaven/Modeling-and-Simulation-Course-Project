"""Secondary readouts on the archived step-5 state bank. Freeze every DDQN."""
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from prompt_pair import ROOT, SEEDS, digest, ensure, read, rows, save, table
from run_step5_boundary import DEVICE, enforce_environment
from step5_probes import Probes, make_bank
from teacher14_common import BASE, LABELS, trained, weights
from train import ExperimentConfig, load_pretrained_ddqn
from verify_teacher14 import check_files


OUT = BASE/"diagnostics"
SRC = BASE/"first_success"
MAIN = BASE/"analysis/b290"
KEYS = ["r2_position","r2_velocity","r2_energy","r2_coast_dx30","r2_swing_steps","direction_balanced"]


def restore(path,sha):
    ensure(digest(path)==sha,"weights")
    model=load_pretrained_ddqn(path,DEVICE)
    ensure(model.impl.device==DEVICE,"probe device")
    return model


def readout(probes,model):
    _,h,q=probes.extract(model)
    ensure(np.isfinite(q).all(),"invalid Q estimates")
    result=probes.ridge(h)
    return {k:result[k] for k in KEYS}


def replay(model,r):
    env=gym.make("MountainCar-v0")
    try:
        obs,_=env.reset(seed=int(r.eval_seed))
        ensure(float(obs[0])==r.start,"same start")
        tr=[]
        for step in range(1,201):
            action=int(model.predict(obs[None,:])[0])
            nxt,reward,done,limit,_=env.step(action)
            tr.append(dict(seed=r.seed,block=r.block,eval_seed=r.eval_seed,step=step,
                           x=float(obs[0]),v=float(obs[1]),action=action,
                           x_next=float(nxt[0]),v_next=float(nxt[1]),goal=int(done)))
            obs=nxt
            if done or limit:
                break
        ensure(done==r.success and len(tr)==-r.reward,"changed control")
        np.testing.assert_array_equal(np.bincount([t["action"] for t in tr],minlength=3),[r.left,r.coast,r.right])
        return tr
    finally:
        env.close()


@torch.no_grad()
def main():
    enforce_environment(ExperimentConfig(seed=SEEDS[0],device="cuda"))
    check_files(MAIN,read(MAIN/"verification.json"))
    meta=read(SRC/"audit.json")
    check_files(SRC,meta)
    old=ROOT/"results/step5_gpu251/features"
    inventory=ROOT/"results/step7_gpu251"
    ensure(digest(inventory/"analysis_files.csv")==read(inventory/"inventory.json")["analysis_files_sha256"],
           "archived readout index")
    prior={r["path"]:r["sha256"] for r in rows(inventory/"analysis_files.csv")}
    for path in (old/"bank.csv",old/"core/probe_by_seed.csv",ROOT/"step5_probes.py"):
        ensure(prior[path.relative_to(ROOT).as_posix()]==digest(path),"unpaired feature data")
    bank=make_bank()
    pd.testing.assert_frame_equal(bank,pd.read_csv(old/"bank.csv",float_precision="round_trip"),
                                  check_dtype=False,atol=1e-12,rtol=1e-12)
    probes=Probes(bank)
    untrained=pd.read_csv(old/"core/probe_by_seed.csv")
    main_data=pd.read_csv(MAIN/"features.csv")
    pool=[]
    for s in SEEDS:
        baseline=untrained[(untrained.layer==2)&(untrained.arm=="untrained")&(untrained.seed==s)]
        ensure(len(baseline)==1,"untrained seed")
        pool.append(dict(arm="init",seed=s,updates=0,**baseline[KEYS].iloc[0].to_dict()))
        for a in LABELS:
            folder=trained(a,s,"offline")
            expected=read(folder/"provenance.json")["models"]["1000"]
            model=restore(folder/"model_1000.d3",expected)
            pool.append(dict(arm=a,seed=s,updates=1000,**readout(probes,model)))
            ref=main_data[(main_data.arm==a)&(main_data.seed==s)&(main_data.block==0)]
            pool.append(dict(arm=a,seed=s,updates=3000,**ref[KEYS].iloc[0].to_dict()))
    detailed,traces=[],[]
    frame=pd.read_csv(SRC/"episodes.csv",float_precision="round_trip")
    first=meta["first"]
    example=int(frame[(frame.block==first)&(frame.success==1)].eval_seed.min())
    for r in pd.read_csv(SRC/"summary.csv").itertuples():
        model=restore(weights(r.arm,r.seed,r.block),r.sha256)
        result=readout(probes,model)
        if r.block!=first:
            old_row=main_data[(main_data.arm==r.arm)&(main_data.seed==r.seed)&(main_data.block==r.block)]
            np.testing.assert_allclose([result[k] for k in KEYS],old_row[KEYS].iloc[0],atol=1e-8,rtol=1e-7)
        detailed.append(dict(arm=r.arm,seed=r.seed,block=r.block,**result))
        trial=frame[(frame.eval_seed==example)&(frame.block==r.block)].iloc[0]
        traces.extend(replay(model,trial))
    table(OUT/"offline.csv",pool)
    table(OUT/"crossing.csv",detailed)
    table(OUT/"example.csv",traces)
    save(OUT/"audit.json",dict(example=example,bank=digest(old/"bank.csv"),test=int(probes.test.sum()),
        untrained=digest(old/"core/probe_by_seed.csv"),main=digest(MAIN/"features.csv"),event=digest(SRC/"audit.json"),
        sources={f:digest(ROOT/f) for f in ("inspect_teacher14_features.py","step5_probes.py")},
        files={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))}))
    print(pd.DataFrame(pool).groupby(["arm","updates"])[KEYS].mean().round(5).to_string())
    print(pd.DataFrame(detailed).round(5).to_string(index=False))
    print("example",example,"test states",int(probes.test.sum()))


if __name__=="__main__":
    main()
