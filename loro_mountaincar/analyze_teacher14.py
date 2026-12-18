"""Replay C14 and A, compare teachers, and run training-free nearest-neighbor controls."""
import argparse

import gymnasium as gym
import numpy as np
import pandas as pd

from analyze_prompt_data import compare, summary
from analyze_teacher_lookup import evaluate
from analyze_teacher_prefix import coverage,reference_states
from prompt_pair import ROOT,SEED,digest,ensure,read,save,table
from teacher14_common import (A_BASE,A_PROTOCOL,BASE,DATA,LABELS,PANEL,REFERENCE,SELECTION,
                             inputs,series,source)

OUT=BASE/"teachers"


def episodes(arm,group):
    d=series(arm,group)
    name=f"{arm}{group}"
    folder=source(arm)
    trace=pd.read_csv(folder/f"{name}_steps.csv",float_precision="round_trip")
    timing=pd.read_csv(folder/f"{name}_calls.csv")
    np.testing.assert_array_equal(trace[["x","v"]],d["observations"])
    np.testing.assert_array_equal(trace[["x_next","v_next"]],d["next_observations"])
    for key,dest in (("episode","episodes"),("action","actions"),("reward","rewards"),
                     ("terminated","terminated"),("truncated","truncated")):
        np.testing.assert_array_equal(trace[key],d[dest])
    ensure(trace.arm.eq(arm).all() and (trace.seed==SEED+200*group+trace.step-1).all(),"teacher stream")
    np.testing.assert_array_equal(timing.step,np.arange(1,len(timing)+1))
    np.testing.assert_array_equal(trace.groupby("step").size().to_numpy(),timing["count"])
    items=[]
    for ep,df in trace.groupby("episode"):
        np.testing.assert_array_equal(df.step,np.arange(1,len(df)+1))
        a,v=df.action.to_numpy(),df.v.to_numpy()
        counts=np.bincount(a,minlength=3)
        items.append(dict(arm=arm,episode=int(ep),split="train" if group==0 else "held_out",
            x0=float(df.x.iloc[0]),steps=len(df),reached=int(df.terminated.iloc[-1]),
            truncated=int(df.truncated.iloc[-1]),reward=int(df.reward.sum()),
            left=int(counts[0]),coast=int(counts[1]),right=int(counts[2]),
            switches=int((a[1:]!=a[:-1]).sum()),peak=float(df.x_next.max()),low=float(df.x_next.min()),
            peak_speed=float(df.v_next.abs().max()),moving_left=int((v<0).sum()),
            left_when_left=int(((v<0)&(a==0)).sum()),moving_right=int((v>0).sum()),
            right_when_right=int(((v>0)&(a==2)).sum()),with_motion=int((a==np.where(v<0,0,2)).sum()),
            fallback=int(df.fallback.sum()),invalid_last_digit=int(df.invalid_last_digit.sum()),
            no_digit=int(df.no_digit.sum()),capped=int(df.hit_cap.sum())))
    usage=dict(arm=arm,group=group,transitions=len(trace),calls=len(timing),seconds=timing.seconds.sum(),
               in_tokens=trace.prompt_tokens.sum(),out_tokens=trace.generated_tokens.sum(),
               max_output=trace.generated_tokens.max())
    return items,usage


def direction_counts(through):
    """Exploratory split after the first 100 steps. Suppress ambiguous rounded speeds separately."""
    for arm in LABELS:
        trace=pd.concat([pd.read_csv(source(arm)/f"{arm}{g}_steps.csv",float_precision="round_trip")
                         for g in range(through)],ignore_index=True)
        for split,subset in (("train",trace.episode<=10),("held_out",trace.episode>10),("all",trace.episode>0)):
            if not subset.any():
                continue
            for period,window in (("first100",trace.step<=100),("full",trace.step>0)):
                batch=trace[subset&window]
                for motion,mask in (("left",batch.v<0),("right",batch.v>0),("zero",batch.v==0)):
                    part=batch[mask]
                    visible=part.v.map(lambda v:f"{abs(v):.3f}"!="0.000")
                    counts=np.bincount(part.action,minlength=3)
                    clean=np.bincount(part.loc[visible,"action"],minlength=3)
                    yield dict(arm=arm,split=split,period=period,motion=motion,steps=len(part),
                        left=counts[0],coast=counts[1],right=counts[2],nonzero_text=int(visible.sum()),
                        nonzero_left=clean[0],nonzero_coast=clean[1],nonzero_right=clean[2])


def lookup_controls():
    sims=[gym.make("MountainCar-v0") for _ in range(32)]
    try:
        bank=reference_states(sims[0])
        old=pd.read_csv(A_BASE/"teachers/lookup_episodes.csv")
        tests,stats=[],[]
        choices=list(LABELS)
        if sum(read(DATA/"C0.json")["lengths"])<2000:
            choices.append("Aeq")
        for arm in choices:
            data=inputs(arm)
            for key,x in (("standard",data.observations),("author_shift",data.next_observations)):
                samples=np.column_stack([x,data.actions])
                if arm=="A":
                    records=old[(old.arm=="A")&(old["keys"]==key)].drop(columns=["keys","arm"]).to_dict("records")
                else:
                    records=list(evaluate(sims,samples,5,range(940000,940320)))
                records.sort(key=lambda r:r["seed"])
                ensure([e["seed"] for e in records]==list(range(940000,940320)),"lookup test set")
                tests.extend(dict(arm=arm,keys=key,**e) for e in records)
                rec=dict(arm=arm,keys=key,steps=len(samples),n=len(records),
                         reached=sum(t["reached"] for t in records),mean_steps=np.mean([t["steps"] for t in records]))
                for k,scale in (("fine",.5),("base",1.),("coarse",2.)):
                    rec["state_"+k],rec["pair_"+k]=coverage(bank,samples,scale)
                stats.append(rec)
        table(OUT/"lookup_episodes.csv",tests)
        table(OUT/"lookup.csv",stats)
        print(pd.DataFrame(stats)[["arm","keys","steps","reached","mean_steps"]].to_string(index=False))
    finally:
        for env in sims:
            env.close()


def analyze(through=3):
    audit=OUT/"audit.json"
    if audit.exists():
        ensure(read(audit)["groups"]<=through,"cannot overwrite complete results with partial data")
    eps,costs,summary_rows,contrasts=[],[],[],[]
    for arm in LABELS:
        for g in range(through):
            batch,cost=episodes(arm,g)
            eps.extend(batch)
            costs.append(cost)
    df=pd.DataFrame(eps)
    prev=pd.read_csv(A_BASE/"teachers/episodes.csv")
    a=prev[(prev.arm=="A")&(prev.episode<=10*through)].reset_index(drop=True)
    pd.testing.assert_frame_equal(df[df.arm=="A"].reset_index(drop=True),a,check_exact=False,rtol=1e-12,atol=1e-12)
    for split in ("train","held_out","all"):
        part=df if split=="all" else df[df.split==split]
        if part.empty:
            continue
        both=[part[part.arm==arm] for arm in LABELS]
        summary_rows.extend([summary(x,split) for x in both])
        for r in compare(both,split):
            r["mean_C_minus_A"]=r.pop("mean_B_minus_A")
            contrasts.append(r)
    ensure(len(df)==through*20,"trajectory count")
    for file,records in (("episodes",eps),("costs",costs),("summary",summary_rows),("differences",contrasts)):
        table(OUT/f"{file}.csv",records)
    table(OUT/"directions.csv",list(direction_counts(through)))
    lookup_controls()
    save(audit,dict(groups=through,episodes=len(df),transitions=int(df.steps.sum()),
        baseline=A_PROTOCOL,protocol=digest(DATA/"protocol.json"),
        sources={p:digest(ROOT/p) for p in ("analyze_teacher14.py","teacher14_common.py","analyze_prompt_data.py",
                                             "analyze_teacher_prefix.py","analyze_teacher_lookup.py")},
        inputs={f"{a}{i}":digest(source(a)/f"{a}{i}.json") for a in LABELS for i in range(through)},
        files={f.name:digest(f) for f in sorted(OUT.glob("*.csv"))}))
    print(pd.DataFrame(summary_rows)[["arm","split","episodes","steps","reached","left","right","left_if_left",
          "avg_peak","avg_peak_speed","fallback"]].round(5).to_string(index=False))


def rates(matrix,target):
    n,m=matrix.shape
    ensure(n>1 and m>0 and np.isin(matrix,[0,1,2]).all(),"bad panel matrix")
    counts=np.stack([(matrix==act).sum(axis=0) for act in range(3)])
    action=counts[target]
    pairs=int((action*(action-1)).sum())
    denom=int(action.sum())*(n-1)
    return dict(states=m,queries=n*m,with_motion=int(action.sum()),rate=float(action.sum()/(m*n)),
        majority=int((action>n/2).sum()),always=int((action==n).sum()),never=int((action==0).sum()),
        majority_left=int((counts[0]>n/2).sum()),majority_right=int((counts[2]>n/2).sum()),
        repeat_pairs=pairs,conditional_pairs=denom,repeat_if_with_motion=pairs/denom if denom else None,
        same_action=float((counts*(counts-1)).sum()/(m*n*(n-1))),
        **{f"states_with_{j}":int((action==j).sum()) for j in range(n+1)})


def summarize_panel():
    selection=pd.DataFrame(read(REFERENCE/"selection.json"))
    ensure(digest(REFERENCE/"selection.json")==SELECTION,"wrong states")
    responses,details,totals,usage=[],[],[],[]
    for i in range(1,6):
        frame=pd.read_csv(PANEL/f"r{i}_actions.csv",float_precision="round_trip")
        old=pd.read_csv(REFERENCE/("actions.csv" if i==1 else f"repeats/r{i}_actions.csv"),float_precision="round_trip")
        for field in ("episode","step","x","v"):
            np.testing.assert_array_equal(frame[field],selection[field])
        for field in ("seed","A","fallback_A"):
            np.testing.assert_array_equal(frame[field],old[field])
        calls=pd.read_csv(PANEL/f"r{i}_calls.csv")
        np.testing.assert_array_equal(calls.group,np.arange(20*i,20*(i+1)))
        ensure(calls.tokens.sum()==frame.generated_tokens.sum(),"panel token totals")
        usage.append(dict(stream=i,seconds=calls.seconds.sum(),tokens=calls.tokens.sum(),fallback=frame.fallback_C.sum()))
        responses.append(frame)
    prior=pd.read_csv(REFERENCE/"repeats/summary.csv")
    votes=selection[["episode","step","x","v"]].copy()
    for a in LABELS:
        answers=np.stack([s[a].to_numpy() for s in responses])
        for j in range(3):
            votes[f"{a}_vote{j}"]=(answers==j).sum(0)
    for side,mask,target in (("left",selection.v<0,0),("right",selection.v>0,2)):
        ensure(mask.sum()==100,"state balance")
        for a in LABELS:
            mx=np.stack([s.loc[mask,a].to_numpy() for s in responses])
            r=rates(mx,target)
            if a=="A":
                old=prior[(prior.arm==a)&(prior.motion==side)].iloc[0]
                ensure(all(np.isclose(r[k],old[k]) for k in r if k in old.index),"7B panel replication")
            totals.append(dict(motion=side,arm=a,**r))
        for i,frame in enumerate(responses,1):
            a,c=frame.loc[mask,"A"],frame.loc[mask,"C"]
            details.append(dict(motion=side,stream=i,n=len(a),A_with_motion=int((a==target).sum()),
                                C_with_motion=int((c==target).sum()),delta=int((c==target).sum()-(a==target).sum()),
                                changed_toward=int(((a!=target)&(c==target)).sum()),
                                changed_away=int(((a==target)&(c!=target)).sum()),changed_choice=int((a!=c).sum())))
    for name,record in (("by_stream",details),("summary",totals),("votes",votes.to_dict("records")),("costs",usage)):
        table(PANEL/f"{name}.csv",record)
    save(PANEL/"audit.json",dict(protocol=digest(DATA/"protocol.json"),selection=SELECTION,
         source=digest(ROOT/"analyze_teacher14.py"),files={p.name:digest(p) for p in sorted(PANEL.glob("*.csv"))}))
    print(pd.DataFrame(totals)[["motion","arm","rate","majority","repeat_if_with_motion"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,choices=(1,2,3),default=3)
    p.add_argument("--panel",action="store_true")
    opt=p.parse_args()
    analyze(opt.through)
    if opt.panel:
        summarize_panel()
