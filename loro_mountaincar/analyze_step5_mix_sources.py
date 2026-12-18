"""Compare 2,000-transition initial FIFOs, optionally adding action-order controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step5_controls import aggregate, score
from analyze_step5_features import model_steps
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from run_step5_actions import (PERMUTATION_SEED, dest as action_dest, replay_actions,
                               ARMS as ACTIONS)
from run_step5_boundary import ROOT, SEEDS, check, initial_state, read, sha
from run_step5_controls import folder
from run_step5_mix_sources import N, dest, episodes_for
from step5_metrics import SUMMARY, completed, fixed_eval, paired_stats, same_model, valid_rewards
from train import OFFICIAL_DATA

OUT = SUMMARY/"mix_sources"
ARMS = ("mix200","mix_random","mix_policy","online200")
EXTRA = tuple("mix_"+a for a in ACTIONS)


def action_stats():
    records=[]
    for condition in ("llm", *ACTIONS):
        _,c,h = replay_actions(condition)
        for i in range(10):
            idx = slice(i*200,(i+1)*200)
            actions = c.actions[idx]
            x,v = c.next_observations[idx].T
            records.append(dict(source=condition,episode=i+1,replay_sha256=h,
                corpus_sha256=transition_corpus_sha256(c),x0=c.observations[200*i,0],
                n_left=int((actions==0).sum()),n_coast=int((actions==1).sum()),
                n_right=int((actions==2).sum()),n_switch=int((np.diff(actions)!=0).sum()),
                x_min=x.min(),x_max=x.max(),peak_abs_v=np.abs(v).max(),ret=c.rewards[idx].sum()))
    detail=pd.DataFrame(records)
    check(detail.groupby("episode").x0.nunique().eq(1).all(),"start alignment")
    check(detail.ret.eq(-200).all() and detail.replay_sha256.nunique()==3,"action data")
    return detail


def verify(arm,seed):
    anchor = folder("mix200",seed)
    ref = read(anchor/"provenance.json")
    check(arm in (*ARMS,*EXTRA),"unknown condition")
    source = {"mix200":"llm","online200":None}.get(arm,arm.removeprefix("mix_"))
    old = arm in ("mix200","online200")
    path = folder(arm,seed) if old else (action_dest if arm in EXTRA else dest)(source,seed)
    b = 5990 if old else N
    runner = ("run_step5_controls.py" if old else
              "run_step5_actions.py" if arm in EXTRA else "run_step5_mix_sources.py")
    p,a = completed(path,b,"online_scores.csv",f"models/b{b}.d3",runner)
    check(p["arm"]==arm and p["seed"]==seed and p["target_update_interval"]==200,"condition")
    fp = a["fingerprint"]
    check(a["buffer_count"]==(2000 if source else 0) and a["start_step"]==0 and
          a["optimizer_empty"] and a["initial_rng_sha256"]==ref["initial_rng_sha256"],"matching")
    init = path/"models/b0.d3"
    check(a["initial_model_sha256"]==sha(init),"initial hash")
    same_model(init,anchor/"models/b0.d3")
    first = path/"models/b1.d3"
    if source:
        if arm in EXTRA:
            _,data,replay = replay_actions(source)
            corpus=transition_corpus_sha256(data)
            check(fp["dataset_sha256"]==sha(ROOT/OFFICIAL_DATA)==ref["fingerprint"]["dataset_sha256"]
                  and p["permutation_seed"]==(PERMUTATION_SEED if source=="permuted" else None),
                  "action source")
        else:
            _,corpus,replay = episodes_for(source,seed)
        check(model_steps(initial_state(first))==200,"filled FIFO should update immediately")
    else:
        corpus,replay = "",""
        same_model(first,init)
    if not old:
        check(fp["mix_lib"]==sha(ROOT/"run_step5_controls.py") and fp["corpus_sha256"]==corpus and
              fp["replay_sha256"]==replay and fp["reference"]==sha(anchor/"provenance.json") and
              p["grad_step"]==200*N and p["transition_format"]=="author_shift","data")
    curve = pd.read_csv(path/"online_scores.csv")
    np.testing.assert_array_equal(curve.block,np.arange(1,b+1))
    y = valid_rewards(curve.reward,b)[:N]
    check(p["online_290"]==y[:290].sum(),"online 290")
    info = dict(arm=arm,seed=seed,reused=old,entries=a["buffer_count"],rng=a["initial_rng_sha256"],
                data=corpus,replay=replay,reference_sha256=sha(anchor/"models/b0.d3"),
                start_sha256=sha(init),first_sha256=sha(first),curve_sha256=p["curve_sha256"],
                first_updates=200 if source else 0,provenance_sha256=sha(path/"provenance.json"))
    return info,path,y


def main(actions=False):
    out = SUMMARY/"mix_actions" if actions else OUT
    arms = (*ARMS,*EXTRA) if actions else ARMS
    reference = pd.read_csv(SUMMARY/"controls/interval_only/by_seed.csv")
    raw,fixed,sources = [],[],[]
    for seed in SEEDS:
        for arm in arms:
            record,path,y = verify(arm,seed)
            if actions:
                record["reused"]=arm in ARMS
            print(seed,arm,flush=True)
            for t in (290,N):
                model = path/f"models/b{t}.d3"
                step = model_steps(initial_state(model))
                if arm!="online200":
                    check(step==200*t,"filled updates")
                f = fixed_eval(model,arm,seed)
                row = score(arm,seed,y,200,t,t,int(f.success.sum()))
                if arm in ("mix200","online200"):
                    old = reference[(reference.arm==arm)&(reference.seed==seed)&(reference.horizon==t)].iloc[0]
                    for k in ["online_cumulative_return","fixed64","restricted170"]:
                        check(old[k]==row[k],"interval cross-check")
                raw.append(dict(**row,updates=step))
                record[f"b{t}_sha256"]=sha(model)
                fixed.append(f.assign(block=t))
            sources.append(record)
    by_seed = pd.DataFrame(raw)
    totals = aggregate(by_seed)
    group = pd.DataFrame(sources)
    check(group.groupby("seed").rng.nunique().eq(1).all(),"start RNG")
    check(group[group.entries>0].groupby("seed").replay.nunique().eq(len(arms)-1).all(),"distinct sources")
    contrasts=[("mix200","online200"),("mix200","mix_random"),("mix200","mix_policy"),
               ("mix_random","online200"),("mix_policy","online200")]
    if actions:
        contrasts.extend([("mix200","mix_permuted"),("mix200","mix_right"),
                          ("mix_permuted","mix_right"),("mix_permuted","online200"),
                          ("mix_right","online200")])
        detail=action_stats()
        for key,sub in detail.groupby("source"):
            ref=group[group.arm==("mix200" if key=="llm" else "mix_"+key)]
            check(set(ref.replay)==set(sub.replay_sha256) and set(ref.data)==set(sub.corpus_sha256),
                  "data cross-check")
        if (OUT/"by_seed.csv").exists():
            old=pd.read_csv(OUT/"by_seed.csv")
            prior=by_seed[by_seed.arm.isin(ARMS)].reset_index(drop=True)
            pd.testing.assert_frame_equal(prior,old,check_dtype=False)
    pairs=[]
    for a,b in contrasts:
        u,v = [by_seed[by_seed.arm.eq(arm)].set_index(["seed","horizon"]).sort_index() for arm in (a,b)]
        df = pd.DataFrame(dict(candidate=a,control=b,delta=u["mean"]-v["mean"],
                               fixed_delta=u.fixed64-v.fixed64,time_delta=u.restricted170-v.restricted170))
        pairs.append(df.reset_index())
    pairs=pd.concat(pairs,ignore_index=True)
    deltas=paired_stats(pairs,["candidate","control","horizon"])
    print(totals[["arm","horizon","avg_reward","sd_reward","reached_170","restricted170",
                  "total_success"]].round(3).to_string(index=False))
    print(deltas.round(3).to_string(index=False))
    out.mkdir(exist_ok=True,parents=True)
    if actions:
        atomic_csv(out/"actions.csv",detail)
    for name,frame in dict(by_seed=by_seed,summary=totals,paired=pairs,paired_summary=deltas,
                           fixed_starts=pd.concat(fixed,ignore_index=True),sources=group).items():
        atomic_csv(out/f"{name}.csv",frame)
    atomic_json(out/"audit.json",dict(groups=len(group),new_runs=int((~group.reused).sum()),
                fixed=len(fixed)*64,source_sha256=sha(out/"sources.csv"),script=sha(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions",action="store_true")
    main(**vars(parser.parse_args()))
