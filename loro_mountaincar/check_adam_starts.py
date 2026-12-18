"""Additional-start check on the five reserved 32B behavior cloning pairs only."""
import argparse
from pathlib import Path

import numpy as np

import check_32b_starts as prior
from prompt_pair import digest, ensure, read, save
from reset_adam import BASE, MORE, paths, validate
from run_step5_boundary import enforce_environment
from summarize_mechanism import table
from train import ExperimentConfig

HERE=BASE/"starts320"
A="RBC"


def score(keep,reset,s,b):
    np.testing.assert_array_equal(keep.reset,reset.reset)
    np.testing.assert_array_equal(keep.start,reset.start)
    x=keep.reached.to_numpy()==1
    y=reset.reached.to_numpy()==1
    d=int(y.sum()-x.sum())
    lost=int(np.sum(x & ~y))
    gained=int(np.sum(y & ~x))
    ensure(gained-lost==d,"matched goals")
    return dict(seed=s,block=b,n=len(x),keep=int(x.sum()),reset=int(y.sum()),delta=d,
                lost=lost,gained=gained,kept=int(np.sum(x & y)),missed_by_both=int(np.sum(~x & ~y)),
                keep_score=float(keep.reward.mean()),reset_score=float(reset.reward.mean()),
                delta_score=float((reset.reward-keep.reward).mean()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if not args.verify:
        enforce_environment(ExperimentConfig(device="cuda"))
        HERE.mkdir(parents=True,exist_ok=True)
    ensure(tuple(prior.STARTS)==tuple(range(940000,940320)) and prior.MARKS==(0,10,50,270),"start schedule")
    manifest=read(prior.HERE/"audit.json")
    ensure(manifest["complete"] and manifest["model_count"]==60,"reference")
    inputs=dict(reference=digest(prior.HERE/"audit.json"),reader=digest(Path(prior.__file__)),
                script=digest(Path(__file__)),design=digest(BASE/"starts320.zh-CN.md"))
    files={}
    result=[]
    for s in MORE:
        ref,_,out=paths(A,s)
        validate(A,s,deep=True)
        models=read(out/"schedule.json")["models"]
        for b in prior.MARKS:
            name=f"{A}_{s}_b{b}.csv"
            old=prior.HERE/name
            ensure(digest(old)==manifest["files"][name],"archived data")
            meta=dict(arm=A,seed=s,block=b,model=digest(ref/f"models/b{b}.d3"),code=inputs["reader"])
            keep=prior.validated(old,meta)
            if b==0:
                reset=keep
            else:
                path=HERE/name
                weight=out/f"models/b{b}.d3"
                ensure(digest(weight)==models[str(b)],"wrong model")
                tag=dict(arm=A,seed=s,block=b,model=models[str(b)],code=inputs["reader"],**inputs)
                if not path.with_suffix(".json").exists():
                    ensure(not args.verify,"missing test")
                    prior.one(weight,path,tag)
                reset=prior.validated(path,tag)
                files[name]=digest(path)
            result.append(score(keep,reset,s,b))
            print("ADDITIONAL",s,b,result[-1]["keep"],result[-1]["reset"],flush=True)
    groups=[]
    for b in prior.MARKS:
        rr=[r for r in result if r["block"]==b]
        agg={k:sum(r[k] for r in rr) for k in ("n","keep","reset","delta","lost","gained","kept","missed_by_both")}
        avg={k:sum(r[k] for r in rr)/len(rr) for k in ("keep_score","reset_score","delta_score")}
        ensure(agg["n"]==1600 and agg["keep"]=={0:0,10:1088,50:850,270:1461}[b],"reference count")
        groups.append(dict(block=b,n_seeds=len(rr),**agg,**avg,positive=sum(r["delta"]>0 for r in rr),
                           tie=sum(r["delta"]==0 for r in rr),negative=sum(r["delta"]<0 for r in rr)))
    ensure(len(files)==15 and len(result)==20,"test count")
    data=dict(**inputs,complete=True,additional_episodes=len(files)*len(prior.STARTS),outputs=files,
              by_seed=table(HERE/"by_seed.csv",result,args.verify),groups=table(HERE/"groups.csv",groups,args.verify))
    if args.verify:
        ensure(read(HERE/"audit.json")==data,"audit")
    else:
        save(HERE/"audit.json",data)
    print("OK",[r["reset"] for r in groups])


if __name__=="__main__":
    main()
