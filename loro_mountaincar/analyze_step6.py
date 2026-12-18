"""Common-budget scoring for the 7B/32B MountainCar short matrix."""
import argparse
import numpy as np
import pandas as pd

from audit_step6_cache import BASE, OUT as PAPER
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from prepare_step6 import corpus_for, init_file, offline_dir
from run_step5_boundary import (ROOT, SEED, check, enforce_environment, initial_state,
                                read, sha)
from run_step5_controls import fresh
from run_step5_short import OFFSET, location
from run_step6_matrix import GRID, REUSED, cell_dir, tag
from step5_metrics import (completed, display, fixed_eval, same_model, summary_window, valid_rewards)
from step5_probes import OUT as FEATURES, Probes, coverage, make_bank
from train import ExperimentConfig

OUT = BASE / "analysis"


def ids(item):
    return dict(size=item[0],episodes=item[1],steps=item[2])


def check_offline(item):
    size,n,step = item
    data = corpus_for(size,n)
    p = init_file(size,n,step)
    record = read(offline_dir(size,n) / "provenance.json")
    check(record["fingerprint"]["transition_corpus_sha256"] == transition_corpus_sha256(data)
          and record["transitions"] == data.transition_count and
          record["fingerprint"]["runner"] == sha(ROOT / "prepare_step6.py") and
          record["interval"] == 200 and record["pretrain_seed_reset_after_data_construction"],
          "offline data/config")
    return data,p,record


def offline():
    cfg = ExperimentConfig(seed=SEED, device="cuda")
    enforce_environment(cfg)
    probe = Probes(make_bank())
    model, envs = fresh(cfg)
    for env in envs:
        env.close()
    ref = probe.extract(model)[1]
    rows, starts = [], []
    for item in GRID:
        data,p,record = check_offline(item)
        state = initial_state(p)
        model.impl.modules.q_funcs.load_state_dict(state["q_funcs"])
        _,h,q = probe.extract(model)
        if item == REUSED:
            original = pd.read_csv(FEATURES / "core/fixed_starts.csv")
            f = original[(original.arm == "llm") & (original.phase == "offline") &
                         (original.training_seed == SEED)].copy().rename(columns={"eval_seed":"seed"})
            f = f[["seed","start","peak","success","reward","left","coast","right","training_seed"]]
            f = f.assign(run=tag(*item), model_sha256=sha(p))
        else:
            f = fixed_eval(p, tag(*item), SEED)
        check(len(f) == 64, "offline fixed start count")
        starts.append(f.assign(**ids(item)))
        rows.append(dict(**ids(item), model_sha256=sha(p), reused=record["reused"],
                         successes=f.success.sum(), mean_peak=f.peak.mean(), **coverage(data,probe.frame),
                         **probe.ridge(h), **probe.q_metrics(q), **probe.geometry(h,ref)[0]))
    df = pd.DataFrame(rows)
    print(df[["size","episodes","steps","successes","mean_peak","pre_pair_36","r2_energy","r2_swing_steps",
              "align_balanced"]].round(4).to_string(index=False))
    atomic_csv(OUT / "offline.csv", df)
    atomic_csv(OUT / "offline_starts.csv", pd.concat(starts,ignore_index=True))


def verify_window(item,k,init,record,*,seed=SEED,folder=cell_dir,offline_record=None,
                  runner="run_step6_matrix.py"):
    """Audit one matrix window. Allow the confirmation set's per-seed paths."""
    _,n,step = item
    root = folder(item,k)
    if item == REUSED:
        runner = "run_step5_short.py"
    last = root / f"models/b{300-n}.d3"
    p,a = completed(root,300-n,"curve.csv",f"models/b{300-n}.d3",runner)
    check(p["seed"] == seed and p["online_seed"] == seed+OFFSET and p["segment"] == k
          and p["arm"] == ("llm" if item == REUSED else tag(*item))
          and p["mode"] == "main" and p["target_update_interval"] == 200, "window config")
    check(a["initial_returns"] == record["returns"] and a["buffer_count"] == 0, "source and FIFO")
    fp = a["fingerprint"]
    check(fp["initial_sha256"] == sha(init) and a["start_model_sha256"] == sha(root/"models/b0.d3"),
          "initial files")
    if item != REUSED:
        meta = offline_record or offline_dir(*item[:2])/"provenance.json"
        check(fp["offline_record_sha256"] == sha(meta) and p["size"]==item[0] and
              p["episodes"]==n and p["offline_steps"]==step, "provenance")
    if k == 1:
        prev = init
        ref = read(location("llm",seed,1)/"provenance.json")
        check(a["start_step"] == step and a["ready_rng"] == ref["ready_rng"], "initial RNG and steps")
    else:
        parent = folder(item,k-1)
        prev = parent / f"models/b{300-n}.d3"
        old = read(parent / "progress.json")
        check(fp["parent_sha256"] == old["checkpoint_sha256"] and
              a["start_step"] == old["grad_step"], "previous model")
    same_model(prev,root / "models/b0.d3")
    same_model(prev,root / "models/b1.d3")
    raw = pd.read_csv(root/"curve.csv")
    np.testing.assert_array_equal(raw.point,np.arange(1,301))
    np.testing.assert_array_equal(raw.phase,["prefix"]*n + ["online"]*(300-n))
    online = valid_rewards(raw.reward.to_numpy()[n:],300-n)
    np.testing.assert_array_equal(raw.reward,display(record["returns"],online))
    info = summary_window(record["returns"],online) if n == 10 else None
    if info is None:
        from compare_step4_gpu import curve_metrics
        info = dict(score=raw.reward.sum(),first_online=online[0], **curve_metrics(online))
    check(info["score"] == p["score"], "display score")
    return (dict(score=p["score"],prefix=sum(record["returns"]),prior_online=(k-1)*(300-n),
                 online_blocks=300-n, first_online=info["first_online"], common270=online[:270].sum(),
                 online_sum=online.sum(), time170=info["first_10avg_ge_-170"],
                 first_better=info["first_improved_online_block"], area=info["learning_curve_area"],
                 model_sha256=sha(last), start_rng=a["ready_rng"], checkpoint_sha256=p["checkpoint_sha256"],
                 curve_sha256=sha(root/"curve.csv")), raw, last)


def online():
    rows, curves, starts = [], [], []
    for item in GRID:
        data, init, record = check_offline(item)
        for k in range(1,6):
            metrics, raw, p = verify_window(item,k,init,record)
            group = dict(**ids(item),segment=k)
            if item == REUSED:
                old = pd.read_csv(FEATURES.parent / "analysis/short/fixed_starts.csv")
                f = old[(old.run == "llm") & (old.training_seed == SEED) &
                        (old["mode"] == "main") & (old.segment == k)].copy()
                check(len(f) == 64 and (f.model_sha256 == sha(p)).all(), "window evaluation")
                f = f.drop(columns=["segment","mode","online_seed"]).assign(run=tag(*item))
            else:
                f = fixed_eval(p,tag(*item),SEED)
            starts.append(f.assign(**group))
            rows.append(dict(**group, **metrics, fixed64=int(f.success.sum()), fixed_reward=f.reward.mean(),
                             transitions=data.transition_count, reused=item == REUSED))
            curves.append(raw.assign(**group))
    df = pd.DataFrame(rows)
    grouped = df.groupby(["size","episodes","steps"],sort=False)
    check(len(df) == 70 and grouped.segment.nunique().eq(5).all(), "complete grid")
    summary = grouped.agg(transitions=("transitions","first"), mean=("score","mean"),
                          first=("score","first"), first270=("common270","first"),
                          later_mean=("score",lambda s:s.iloc[1:].mean()), common270_mean=("common270","mean"),
                          initial_success=("fixed64","first"), final_success=("fixed64","last"),
                          all_starts=("fixed64","sum"), reached170=("time170","count")).reset_index()
    reference = pd.read_csv(PAPER / "summary.csv")
    merged = summary.merge(reference,on=["size","episodes","steps"],how="left",
                           suffixes=("_local","_cache"),validate="1:1")
    print(summary.to_string(index=False))
    atomic_csv(OUT / "windows.csv",df)
    atomic_csv(OUT / "summary.csv",summary)
    atomic_csv(OUT / "matched_cache.csv",merged)
    atomic_csv(OUT / "fixed_starts.csv",pd.concat(starts,ignore_index=True))
    atomic_csv(OUT / "display_points.csv",pd.concat(curves,ignore_index=True))
    atomic_json(OUT / "audit.json",dict(cells=len(GRID),windows=len(df),reused_windows=5,neural_device="cuda:0",
                start_rng_sha256=df.iloc[0].start_rng,windows_sha256=sha(OUT/"windows.csv"),
                new_blocks=int(df[~df.reused].online_blocks.sum())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["offline","online"])
    OUT.mkdir(parents=True,exist_ok=True)
    (offline if cli.parse_args().phase == "offline" else online)()
