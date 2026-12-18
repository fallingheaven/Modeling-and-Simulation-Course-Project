"""Re-query the same 200 preselected observations across five paired random streams.

The first stream is borrowed from the original probe and checked byte-for-byte.
Additional streams change only the sampling seed. No environment or learner runs.
"""
import argparse

import numpy as np

from collect_prompt_pair import MANIFEST, cached_call, get_tokenizer, protocol, verify_weights
from probe_prompt_states import OUT as PANEL, choose
from prompt_pair import (ARMS, CACHE, ROOT, digest, ensure, prompt, read, rows, save, table)

DEST = PANEL/"repeats"
REPEATS = 5
BATCHES = 20


def write_or_check(path, records, verify):
    if verify or path.exists():
        ensure(rows(path)==[{k:str(v) for k,v in record.items()} for record in records],
               f"changed data: {path.name}")
    else:
        table(path,records)


def stability(y, target):
    """Rows are random streams, columns are the same states in the same order."""
    n,m = y.shape
    ensure(n>1 and m>0 and np.isin(y,(0,1,2)).all(),"invalid answers")
    count = np.stack([(y==i).sum(axis=0) for i in range(3)])
    k = count[target]
    pairs = int((k*(k-1)).sum())
    den = int(k.sum())*(n-1)
    return dict(states=m,queries=n*m,with_motion=int(k.sum()),
                rate=float(k.mean()/n),majority=int((k>n/2).sum()),always=int((k==n).sum()),
                never=int((k==0).sum()),repeat_pairs=pairs,conditional_pairs=den,
                repeat_if_with_motion=pairs/den if den else None,
                same_action=float((count*(count-1)).sum()/(m*n*(n-1))),
                **{f"states_with_{j}":int((k==j).sum()) for j in range(n+1)})


def one_round(rep, inputs, tok, models, verify):
    calls, actions = [], []
    for j in range(BATCHES):
        group = rep*BATCHES+j
        sub = inputs[10*j:10*j+10]
        ids = [200*(e-1)+t for e,t,_ in sub]
        obs = [s for _,_,s in sub]
        answers={}
        for arm in (ARMS if j%2==0 else ARMS[::-1]):
            decoded,seconds,sha=cached_call(arm,group,1,ids,obs,tok,models,verify or rep==1)
            answers[arm]=decoded
            calls.append(dict(batch=j,arm=arm,seconds=seconds,
                              tokens=sum(v["generated_tokens"] for v in decoded),sha256=sha))
        for (episode,step,state),a,b in zip(sub,answers["A"],answers["B"]):
            ensure(a["seed"]==b["seed"]==42069+200*group,"unpaired generation")
            actions.append(dict(episode=episode,step=step,x=float(state[0]),v=float(state[1]),
                                seed=a["seed"],A=a["action"],B=b["action"],
                                fallback_A=a["fallback"],fallback_B=b["fallback"]))
        if not verify and rep>1:
            save(CACHE/"repeated_progress.json",dict(repetition=rep,paired_states=len(actions),group=group))
        if j%5==4:
            print("stream",rep,"paired",len(actions),flush=True)
    if rep==1:
        write_or_check(PANEL/"calls.csv",calls,True)
        write_or_check(PANEL/"actions.csv",actions,True)
    else:
        write_or_check(DEST/f"r{rep}_calls.csv",calls,verify)
        write_or_check(DEST/f"r{rep}_actions.csv",actions,verify)
    return actions


def summarize(streams, verify):
    y={a:np.array([[r[a] for r in stream] for stream in streams]) for a in ARMS}
    masks=[("left",0,np.array([r["v"]<0 for r in streams[0]])),
           ("right",2,np.array([r["v"]>0 for r in streams[0]]))]
    summary, details=[],[]
    for side,target,mask in masks:
        ensure(mask.sum()==100,"incorrect state bank")
        for a in ARMS:
            summary.append(dict(motion=side,arm=a,**stability(y[a][:,mask],target)))
        for i,stream in enumerate(streams):
            x,z=[y[a][i,mask] for a in ARMS]
            details.append(dict(motion=side,stream=i+1,n=len(x),
                                A_with_motion=int((x==target).sum()),B_with_motion=int((z==target).sum()),
                                delta=int((z==target).sum()-(x==target).sum()),
                                changed_toward=int(((x!=target)&(z==target)).sum()),
                                changed_away=int(((x==target)&(z!=target)).sum()),
                                changed_choice=int((x!=z).sum())))
    write_or_check(DEST/"summary.csv",summary,verify)
    write_or_check(DEST/"by_stream.csv",details,verify)
    state_votes=[]
    for i,r in enumerate(streams[0]):
        state_votes.append(dict(episode=r["episode"],step=r["step"],x=r["x"],v=r["v"],
                                **{f"{a}_vote{j}":int((y[a][:,i]==j).sum()) for a in ARMS for j in range(3)}))
    write_or_check(DEST/"votes.csv",state_votes,verify)
    return summary


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    verify=cli.parse_args().verify
    inputs=choose()
    original=read(PANEL/"audit.json")
    selection=[dict(episode=e,step=t,x=float(s[0]),v=float(s[1]),text=prompt("A",s)[1]["content"])
               for e,t,s in inputs]
    ensure(read(PANEL/"selection.json")==selection and digest(PANEL/"selection.json")==original["input"]
           and digest(ROOT/"probe_prompt_states.py")==original["script"],"changed state list")
    ensure(read(MANIFEST)==protocol(verify_weights()) and digest(MANIFEST)==original["protocol"],
           "unexpected generation setup")
    job=dict(script=digest(ROOT/"repeat_prompt_probe.py"),protocol=digest(MANIFEST),
             selection=digest(PANEL/"selection.json"),first=digest(PANEL/"actions.csv"),
             streams=REPEATS,batches=BATCHES,initial_batch=20)
    plan=DEST/"protocol.json"
    if plan.exists() or verify:
        ensure(read(plan)==job,"changed replication setup")
    else:
        save(plan,job)
    tok,models=get_tokenizer(),[]
    streams=[one_round(rep,inputs,tok,models,verify) for rep in range(1,REPEATS+1)]
    ensure(len({r["seed"] for stream in streams for r in stream})==REPEATS*BATCHES,
           "seed reuse between batches")
    summary=summarize(streams,verify)
    report=dict(protocol=digest(plan),files={f.name:digest(f) for f in sorted(DEST.glob("*.csv"))},
                fallbacks={a:sum(r[f"fallback_{a}"] for s in streams for r in s) for a in ARMS})
    if verify:
        ensure(read(DEST/"audit.json")==report,"repeated analysis digest")
    else:
        save(DEST/"audit.json",report)
    print("Verified" if verify else "Saved",summary,flush=True)


if __name__=="__main__":
    main()
