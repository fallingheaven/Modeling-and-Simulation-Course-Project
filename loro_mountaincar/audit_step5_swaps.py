"""Greedy, no-update H2/Q-head interventions within each archived seed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from compare_pretrain_repeats import fixed_start_results
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, BASE, ROOT, SEEDS, check, initial_state, sha, source)
from run_step5_controls import fresh, weights_hash
from step5_metrics import SUMMARY
from train import ExperimentConfig

OUT = SUMMARY / "swaps"
STAGES = ("offline","long")


def splice(encoder,head):
    check(encoder.keys() == head.keys(),"different networks")
    check(all(name.startswith(("0._encoder.","0._fc.")) for name in encoder), "unknown module")
    return {name: (encoder[name] if name.startswith("0._encoder.") else head[name]) for name in encoder}


def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    ref = pd.read_csv(BASE / "features/core/fixed_starts.csv")
    rows,stats = [],[]
    for seed in SEEDS:
        model,envs = fresh(ExperimentConfig(device="cuda",seed=seed))
        for env in envs:
            env.close()
        net = model.impl.modules.q_funcs[0]
        net.eval()
        for arm in ARMS:
            p,_,_ = source(arm,seed)
            files = {"offline":p/"models/initial.d3","long":p/"models/round_01.d3"}
            weights = {tag:initial_state(path)["q_funcs"] for tag,path in files.items()}
            for enc in STAGES:
                for head in STAGES:
                    net_state = splice(weights[enc],weights[head])
                    model.impl.modules.q_funcs.load_state_dict(net_state)
                    e,h = weights_hash(net.encoder),weights_hash(net._fc)
                    if enc == head:
                        selected = ref[(ref.training_seed==seed)&(ref.phase==enc)&(ref.arm==arm)]
                        f = selected[["eval_seed","start","peak","success","reward","left","coast","right"]].copy()
                    else:
                        f = fixed_start_results(model,arm).rename(columns={"seed":"eval_seed"}).drop(columns="run")
                    np.testing.assert_array_equal(f.eval_seed,np.arange(100000,100064))
                    check(weights_hash(net.encoder)==e and weights_hash(net._fc)==h, "evaluation modified model")
                    check(model.grad_step==0 and not model.impl.modules.optim.state, "training occurred")
                    info = dict(arm=arm,training_seed=seed,encoder=enc,head=head)
                    rows.append(f.assign(**info))
                    stats.append(dict(**info,successes=f.success.sum(),mean_reward=f.reward.mean(),
                        mean_peak=f.peak.mean(),left=f.left.sum(),coast=f.coast.sum(),right=f.right.sum(),
                        encoder_sha256=e,head_sha256=h,encoder_file_sha256=sha(files[enc]),
                        head_file_sha256=sha(files[head])))
            print(arm,seed,flush=True)
    df = pd.DataFrame(stats)
    check(df.groupby(["arm","training_seed","encoder"]).encoder_sha256.nunique().eq(1).all() and
          df.groupby(["arm","training_seed","head"]).head_sha256.nunique().eq(1).all(), "swap identity")
    agg = df.groupby(["arm","encoder","head"],sort=False).agg(
        seeds=("training_seed","nunique"),successes=("successes","sum"),reward=("mean_reward","mean"),
        peak=("mean_peak","mean"),full64=("successes",lambda s:(s==64).sum())).reset_index()
    print(agg.round(3).to_string(index=False))
    atomic_csv(OUT/"starts.csv",pd.concat(rows,ignore_index=True))
    atomic_csv(OUT/"by_seed.csv",df)
    atomic_csv(OUT/"summary.csv",agg)
    atomic_json(OUT/"audit.json",dict(source=sha(ROOT/"audit_step5_swaps.py"),starts=sha(OUT/"starts.csv"),
                new_inferences=30*64,reused_inferences=30*64,updates=0))


if __name__ == "__main__":
    audit()
