"""Verify the selected five-seed, five-window comparison without RL fitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step6 import OUT as SCREEN, ids, verify_window
from analyze_step5_features import model_steps
from compare_step4_gpu import curve_metrics
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from prepare_step7 import BASE, GRID, corpus_for, load_record, record_path
from run_step5_boundary import ROOT, SEED, SEEDS, check, enforce_environment, initial_state, read, sha
from run_step5_short import OFFSET
from run_step6_matrix import REUSED, tag
from run_step7_confirmation import path_for, reused
from step5_metrics import SUMMARY, fixed_eval, paired_stats, valid_rewards
from train import ExperimentConfig

OUT = BASE/"analysis"
CANDIDATE = "7b_20_1000"
CONTRASTS = [(CANDIDATE,control) for control in
             ("7b_10_1000","7b_20_3000","random_20_1000","7b_10_3000")]
CONTRASTS += [("7b_10_1000","random_10_1000"),("random_20_1000","random_10_1000"),
              ("7b_10_3000","7b_10_1000"),("7b_20_3000","7b_10_3000")]


def verify(item,seed,k):
    init,record = load_record(item,seed)
    name,n,step = item
    meta = record_path(name,n,seed)
    if k==1:
        corpus = corpus_for(name,n,seed)
        fp = record["fingerprint"]
        check(transition_corpus_sha256(corpus)==fp["transition_corpus_sha256"],"source data")
        env = enforce_environment(ExperimentConfig(device="cuda",seed=seed,method="llm-author-shift"))
        check(all(fp[key]==value for key,value in env.items()),"pretraining environment")
    runner = "run_step6_matrix.py" if reused(item,seed) else "run_step7_confirmation.py"
    def folder(selected,segment):
        return path_for(selected,seed,segment)
    metrics,raw,last = verify_window(item,k,init,record,seed=seed,folder=folder,
                                    offline_record=meta,runner=runner)
    p = last.parent.parent
    a = read(p/"provenance.json")
    if not reused(item,seed):
        check(a["fingerprint"]["prepare_lib"]==sha(ROOT/"prepare_step7.py"),"prepare library")
    metrics.update(initial_sha256=sha(init),record_sha256=sha(meta),
                   provenance_sha256=sha(p/"provenance.json"),corpus_sha256=record["fingerprint"]["transition_corpus_sha256"])
    return metrics,raw,last


def old_starts():
    old = pd.read_csv(SUMMARY/"short/fixed_starts.csv")
    old = old[old.run.eq("llm")&old["mode"].eq("main")].drop(columns=["mode","online_seed"])
    old = old.assign(run=tag(*REUSED))
    ref = pd.read_csv(SCREEN/"fixed_starts.csv")
    ref = ref[(ref["size"]=="7b")&(ref.episodes.isin([10,20]))&(ref.run!=tag(*REUSED))]
    ref = ref.drop(columns=["size","episodes","steps"])
    available = pd.concat([old,ref],ignore_index=True)
    check(len(available)==40*64 and not available.duplicated(
        ["run","training_seed","segment","seed"]).any(),"archived fixed starts")
    return available


def common_metrics(parts):
    """Equal online budget. Points after block 280 have different FIFO histories."""
    y = np.concatenate(parts)
    check(len(parts)==5 and len(y) in (1400,1450) and len(set(map(len,parts)))==1,"five rounds")
    periods = {}
    for count in (270,1400):
        values = valid_rewards(y[:count],count)
        stats = curve_metrics(values)
        hit = stats["first_10avg_ge_-170"]
        periods.update({f"sum{count}":values.sum(),f"area{count}":stats["learning_curve_area"],
                        f"hit{count}":hit,f"wait{count}":hit or count,
                        f"ever{count}":hit is not None,f"last100_at_{count}":stats["last_100_mean"]})
    return periods


def paired(df):
    records = []
    for a,b in CONTRASTS:
        x,y = [df[df.arm.eq(s)].set_index("seed").sort_index() for s in (a,b)]
        check(x.index.tolist()==y.index.tolist()==list(SEEDS),"incomplete pairs")
        record = pd.DataFrame(dict(candidate=a,control=b,delta=x.score-y.score,
            first270=x.sum270-y.sum270,delta1400=x.sum1400-y.sum1400,
            wait270=x.wait270-y.wait270,wait1400=x.wait1400-y.wait1400,
            first_fixed=x.initial_success-y.initial_success,last_fixed=x.final_success-y.final_success,
            all_fixed=x.successes-y.successes))
        records.append(record.reset_index())
    table = pd.concat(records,ignore_index=True)
    group = ["candidate","control"]
    stats = []
    for label,sub in (("all",table),("new",table[table.seed.ne(SEED)])):
        for metric in ("delta","first270","delta1400","wait270","wait1400","first_fixed","last_fixed","all_fixed"):
            item = paired_stats(sub,group,metric)
            item = item.rename(columns={"wins":"positive","ties":"zero","losses":"negative"})
            stats.append(item.assign(metric=metric,subset=label))
    return table,pd.concat(stats,ignore_index=True)


def aggregate(seeds):
    rows = []
    for label,sub in (("all",seeds),("new",seeds[seeds.seed.ne(SEED)])):
        by = sub.groupby("arm",sort=False)
        stats = by.agg(n=("seed","size"),mean=("score","mean"),sd=("score","std"),
                       median=("score","median"),first270=("sum270","mean"),common1400=("sum1400","mean"),
                       area1400=("area1400","mean"),ever270=("ever270","sum"),ever1400=("ever1400","sum"),
                       wait270=("wait270","mean"),wait1400=("wait1400","mean"),
                       floor=("floor","sum"),first_fixed=("initial_success","sum"),
                       last_fixed=("final_success","sum"),all_fixed=("successes","sum"))
        rows.append(stats.reset_index().assign(subset=label))
    return pd.concat(rows,ignore_index=True)


def early_fixed():
    """At the same update budget, reuse only checkpoints that actually exist."""
    records,starts=[],[]
    for seed in SEEDS:
        for item in GRID:
            arm=tag(*item)
            root=path_for(item,seed,1)
            for t in ([200] if item==REUSED else [200,270]):
                p=root/f"models/b{t}.d3"
                step=model_steps(initial_state(p))
                check(step==item[2]+200*t-258,"first-round early update count")
                f=fixed_eval(p,arm,seed)
                check(len(f)==64 and f.model_sha256.eq(sha(p)).all(),"early starts")
                records.append(dict(arm=arm,seed=seed,online_seed=seed+OFFSET,block=t,
                                    updates=step,successes=int(f.success.sum()),avg_reward=f.reward.mean(),
                                    model_sha256=sha(p),model=p.relative_to(ROOT).as_posix()))
                starts.append(f.assign(block=t,online_seed=seed+OFFSET))
    table=pd.DataFrame(records)
    check(len(table)==55 and not table.duplicated(["seed","arm","block"]).any(),"early coverage")
    stats=[]
    for label,part in (("all",table),("new",table[table.seed!=SEED])):
        g=part.groupby(["block","arm"],sort=False)
        s=g.agg(n=("seed","size"),successes=("successes","sum"),
                any_success=("successes",lambda x:(x>0).sum()),
                all64=("successes",lambda x:(x==64).sum()),avg_reward=("avg_reward","mean"),
                sd_reward=("avg_reward","std")).reset_index()
        s["trials"]=64*s.n
        stats.append(s.assign(subset=label))
    return pd.concat(starts,ignore_index=True),table,pd.concat(stats,ignore_index=True)


def analyze():
    available = old_starts()
    rows,curves,starts,seed_data = [],[],[],[]
    for seed in SEEDS:
        for item in GRID:
            arm = tag(*item)
            key = dict(**ids(item),arm=arm,seed=seed,online_seed=seed+OFFSET,reused=reused(item,seed))
            print("Verifying",arm,seed,flush=True)
            sample,parts = [],[]
            for k in range(1,6):
                m,raw,p = verify(item,seed,k)
                if key["reused"]:
                    f = available[(available.run==arm)&(available.training_seed==seed)&
                                  (available.segment==k)].drop(columns="segment")
                else:
                    f = fixed_eval(p,arm,seed)
                check(len(f)==64 and f.model_sha256.eq(sha(p)).all(),"fixed weights")
                np.testing.assert_array_equal(np.sort(f.seed),np.arange(100000,100064))
                starts.append(f.assign(**ids(item),segment=k,online_seed=seed+OFFSET,reused=key["reused"]))
                curves.append(raw.assign(**key,segment=k))
                parts.append(raw[raw.phase.eq("online")].reward.to_numpy())
                sample.append(dict(**key,segment=k,**m,fixed64=int(f.success.sum()),fixed_mean=f.reward.mean()))
            rows.extend(sample)
            series = pd.DataFrame(sample)
            seed_data.append(dict(**key,**common_metrics(parts),score=series.score.mean(),
                                  floor=series.score.eq(-60000).sum(),initial_success=series.fixed64.iloc[0],
                                  final_success=series.fixed64.iloc[-1],successes=series.fixed64.sum()))
    windows,by_seed = pd.DataFrame(rows),pd.DataFrame(seed_data)
    new_blocks = int(windows[~windows.reused].online_blocks.sum())
    check(len(windows)==150 and windows.reused.sum()==40 and new_blocks==31250,"confirmation count")
    check(windows[windows.segment.eq(1)].groupby("seed").start_rng.nunique().eq(1).all(),"online RNG")
    check(windows.groupby(["arm","seed"]).initial_sha256.nunique().eq(1).all(),"initial model")
    np.testing.assert_array_equal(windows.score,windows.area-60000)
    np.testing.assert_array_equal(by_seed.sum270,windows[windows.segment.eq(1)].common270)
    test = windows[(windows.seed==SEED)&(windows["size"]=="7b")].sort_values(["arm","segment"])
    screen = pd.read_csv(SCREEN/"windows.csv")
    ref = test.merge(screen,on=["size","episodes","steps","segment"],validate="1:1")
    check(len(ref)==20,"screening match")
    for field in ("score","common270","fixed64","curve_sha256","model_sha256","start_rng"):
        np.testing.assert_array_equal(ref[field+"_x"],ref[field+"_y"])
    contrasts,stats = paired(by_seed)
    summary = aggregate(by_seed)
    interaction = contrasts[contrasts.control.eq("7b_10_1000")&contrasts.candidate.eq(CANDIDATE)].set_index("seed")
    random = contrasts[contrasts.candidate.eq("random_20_1000")].set_index("seed")
    interaction = (interaction[["delta","first270","delta1400"]]-random[["delta","first270","delta1400"]]).reset_index()
    OUT.mkdir(exist_ok=True,parents=True)
    early,per_model,summary_early=early_fixed()
    for name,data in dict(windows=windows,by_seed=by_seed,summary=summary,paired=contrasts,paired_summary=stats,
                          interaction=interaction,fixed_starts=pd.concat(starts,ignore_index=True),
                          early_fixed_starts=early,early_fixed_by_seed=per_model,early_fixed_summary=summary_early,
                          display_points=pd.concat(curves,ignore_index=True)).items():
        atomic_csv(OUT / f"{name}.csv",data)
    atomic_json(OUT/"audit.json",dict(configs=len(GRID),seeds=list(SEEDS),online_offset=OFFSET,
          windows=len(windows),reused_windows=int(windows.reused.sum()),new_blocks=new_blocks,
          fixed_starts=len(starts)*64,early_fixed_starts=len(early),script_sha256=sha(Path(__file__)),
          analysis_lib=sha(ROOT/"analyze_step6.py"),windows_sha256=sha(OUT/"windows.csv")))
    print(summary.round(2).to_string(index=False))
    print(stats[stats.metric=="delta"].round(2).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reused-only",action="store_true")
    if p.parse_args().reused_only:
        for seed in SEEDS:
            for item in GRID:
                if reused(item,seed):
                    for k in range(1,6):
                        verify(item,seed,k)
        print("All 40 reused windows passed")
    else:
        analyze()
