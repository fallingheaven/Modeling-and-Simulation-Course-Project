"""Read out the same held-out state tasks along matched online training paths.

The first layer and head are evaluated unchanged. Only the second layer enters
the linear regression. No online/offline RL steps, no model or checkpoint edits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step5_features import check_actions, model_steps
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, ROOT, SEED, SEEDS, check, enforce_environment,
                                initial_state, read, sha)
from run_step5_controls import folder, fresh, weights_hash
from step5_metrics import SUMMARY, paired_stats
from step5_probes import OUT, TARGETS, Probes, make_bank
from train import ExperimentConfig

DEST = OUT / "transfer"
SOURCES = {"online200":"untrained", "mix200":"untrained", **{"tune_"+arm:arm for arm in ARMS}}
TIMES = (0,10,50,100,200,290,500,1000)
Y = "r2_swing_steps"


def comparisons(frame):
    key = ["seed","block"]
    tmp = frame.copy()
    starts = tmp[tmp.block.eq(0)][["seed","arm",Y]].rename(columns={Y:"start"})
    tmp = tmp.merge(starts,on=["seed","arm"],validate="m:1")
    tmp["change"] = tmp[Y] - tmp.start
    records = []
    for arm, control in [
        *(("tune_"+a,"online200") for a in ARMS), ("mix200","online200"),
        ("tune_llm","tune_random"), ("tune_llm","tune_policy"), ("tune_llm","mix200")
    ]:
        a, b = [tmp[tmp.arm.eq(side)].set_index(key).sort_index() for side in (arm,control)]
        check(a.index.is_unique and a.index.equals(b.index), "unbalanced transfer snapshots")
        records.append(pd.DataFrame(dict(candidate=arm,control=control,
            delta=a[Y]-b[Y], delta_change=a.change-b.change, diff_initial=a.start-b.start)).reset_index())
    pairs = pd.concat(records, ignore_index=True)
    np.testing.assert_allclose(pairs.delta,pairs.diff_initial+pairs.delta_change,rtol=0,atol=1e-12)
    groups = ["candidate","control","block"]
    result = paired_stats(pairs,groups)
    change = paired_stats(pairs,groups,"delta_change")
    return tmp, pairs, result, change


def main(pilot=False):
    bank = make_bank()
    orig = read(OUT/"core/audit.json")
    check(sha(OUT/"bank.csv")==orig["bank_sha256"] and
          orig["scripts"]["step5_probes.py"]==sha(ROOT/"step5_probes.py"),"probe version")
    check((OUT/"bank.csv").read_text(encoding="utf-8").splitlines()==bank.to_csv(index=False).splitlines(),
          "probe split")
    probes = Probes(bank)
    baseline = pd.read_csv(OUT/"core/probe_by_seed.csv")
    baseline = baseline[(baseline.layer==2)&((baseline.phase=="untrained")|
           ((baseline.phase=="offline")&(baseline.pretrain_step==3000)))]
    check(len(baseline)==20,"source snapshots")
    if not pilot:
        ctrl = SUMMARY / "controls"
        check(sha(ctrl/"sources.csv")==read(ctrl/"audit.json")["input_fingerprint"],"control verification")
        lookup = pd.read_csv(ctrl/"sources.csv").set_index(["arm","seed"])
    rows = []
    for seed in ([SEED] if pilot else SEEDS):
        cfg = ExperimentConfig(seed=seed,device="cuda")
        enforce_environment(cfg)
        model,envs = fresh(cfg)
        for env in envs:
            env.close()
        qnet = model.impl.modules.q_funcs[0]
        head = weights_hash(qnet._fc)
        for arm in (["online200","tune_llm","mix200"] if pilot else SOURCES):
            folder_in = folder(arm,seed)
            info = read(folder_in / "provenance.json")
            check(head==info["head_sha256"] and info["optimizer_empty"] and
                  info["buffer_count"]==(2000 if arm=="mix200" else 0),"start")
            if not pilot:
                ref = lookup.loc[(arm,seed)]
                check(ref.initial_model_sha256==info["initial_model_sha256"] and
                      ref.head_sha256==head and ref.encoder_sha256==info["encoder_sha256"], "initial hash")
            for t in ((0,10) if pilot else TIMES):
                path = folder_in / f"models/b{t}.d3"
                digest = sha(path)
                if not pilot and t in (10,290,1000):
                    check(digest==ref[f"b{t}_sha256"],"control snapshot")
                state = initial_state(path)
                model.impl.modules.q_funcs.load_state_dict(state["q_funcs"])
                _,h,q = probes.extract(model)
                check_actions(model,probes,q)
                stats = probes.ridge(h)
                if t==0:
                    check(digest==info["initial_model_sha256"] and weights_hash(qnet._fc)==head and
                          weights_hash(qnet.encoder)==info["encoder_sha256"] and not state["optim"]["state"],
                          "initial tensors")
                    source = baseline[(baseline.arm==SOURCES[arm])&(baseline.seed==seed)].iloc[0]
                    for name in TARGETS:
                        np.testing.assert_allclose(stats["r2_"+name],source["r2_"+name],atol=1e-7,rtol=0)
                rows.append(dict(arm=arm,seed=seed,block=t,encoder=SOURCES[arm],
                                 grad_step=model_steps(state) if t else 0,
                                 model_sha256=digest,**stats,**probes.q_metrics(q)))
        print("Verified",seed, flush=True)
    df = pd.DataFrame(rows)
    if pilot:
        print(df[["arm","seed","block",Y]].round(4).to_string(index=False))
        return
    check(len(df)==len(TIMES)*len(SEEDS)*len(SOURCES) and
          df.groupby(["arm","block"]).seed.nunique().eq(len(SEEDS)).all(), "seed balance")
    check(np.isfinite(df.select_dtypes("number")).all().all(),"nonfinite transfer data")
    by_seed, pairs, summary, change = comparisons(df)
    groups = by_seed.groupby(["arm","block"],sort=False)
    means = groups.agg(n=("seed","size"),mean=(Y,"mean"),sd=(Y,"std"),median=(Y,"median"),
                     change=("change","mean"),energy=("r2_energy","mean"),
                     velocity=("r2_velocity","mean"),coast=("r2_coast_dx30","mean"),
                     alignment=("align_balanced","mean")).reset_index()
    print(means.pivot(index="block",columns="arm",values="mean").round(4).to_string())
    DEST.mkdir(exist_ok=True,parents=True)
    for name,frame in dict(by_seed=by_seed,summary=means,paired=pairs,paired_summary=summary,
                           change_summary=change).items():
        atomic_csv(DEST / f"{name}.csv",frame)
    atomic_json(DEST / "audit.json",dict(snapshots=len(df),seeds=list(SEEDS),blocks=list(TIMES),
        layer=2,bank_sha256=sha(OUT/"bank.csv"),probe=sha(ROOT/"step5_probes.py"),
        script=sha(Path(__file__)),by_seed=sha(DEST/"by_seed.csv"),sources=sha(ctrl/"sources.csv")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",action="store_true")
    main(cli.parse_args().pilot)
