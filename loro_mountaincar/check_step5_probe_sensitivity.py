"""Post hoc robustness to the number of labelled probe-training trajectories.

Keep held-out validation and test episodes unchanged. Each subset is shared
across all encoder sources. Subsets are diagnostics, not independent samples.
"""
import numpy as np
import pandas as pd

from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, ROOT, SEEDS, check, enforce_environment, initial_state,
                                read, sha, source)
from run_step5_controls import fresh
from step5_probes import OUT as BASE, POLICIES, Probes, make_bank
from train import ExperimentConfig

OUT = BASE / "sensitivity"
SIZES = (1,4,16)
DRAWS = 8


def subsets(bank):
    train = bank[bank.split == "train"]
    seeds = np.stack([train[train.behavior == b].episode_seed.unique() for b in POLICIES])
    for i in range(DRAWS):
        rng = np.random.default_rng(923700+i)
        order = np.stack([rng.permutation(row) for row in seeds])
        for n in SIZES:
            ids = order[:,:n].ravel()
            yield i,n,bank.episode_seed.isin(ids).to_numpy()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    frame = make_bank()
    probe = Probes(frame)
    masks = list(subsets(frame))
    records, collection = [], []
    for i,n,indices in masks:
        check(not (indices & (probe.valid | probe.test)).any(), "leakage")
        for episode in frame.episode_seed[indices].unique():
            collection.append(dict(draw=i,per_behavior=n,episode=episode))
    for seed in SEEDS:
        cfg = ExperimentConfig(seed=seed,device="cuda")
        enforce_environment(cfg)
        model,envs = fresh(cfg)
        for env in envs:
            env.close()
        for arm in ["untrained",*ARMS]:
            if arm != "untrained":
                path = source(arm,seed)[0] / "models/initial.d3"
                model.impl.modules.q_funcs.load_state_dict(initial_state(path)["q_funcs"])
            _,h,_ = probe.extract(model)
            for i,n,indices in masks:
                probe.train = indices
                records.append(dict(arm=arm,seed=seed,draw=i,per_behavior=n,**probe.ridge(h)))
        print(seed,flush=True)
    df = pd.DataFrame(records)
    scores = ["r2_energy","r2_coast_dx30","r2_swing_steps","direction_balanced"]
    by_seed = df.groupby(["arm","seed","per_behavior"])[scores].mean().reset_index()
    core = pd.read_csv(BASE / "core/probe_by_seed.csv")
    full = core[(core.layer==2)&((core.phase=="untrained")|
                               ((core.phase=="offline")&(core.pretrain_step==3000)))]
    full = full[["arm","seed",*scores]].assign(per_behavior=32)
    by_seed = pd.concat([by_seed,full],ignore_index=True)
    summary = by_seed.groupby(["arm","per_behavior"])[scores].mean().reset_index()
    check(np.isfinite(df[scores]).all().all(), "readout finite")
    atomic_csv(OUT / "by_draw.csv",df)
    atomic_csv(OUT / "episodes.csv",pd.DataFrame(collection))
    atomic_csv(OUT / "by_seed.csv",by_seed)
    atomic_csv(OUT / "summary.csv",summary)
    atomic_json(OUT / "audit.json",dict(layer=2,draws=DRAWS,fit_episodes=[k*4 for k in SIZES],
                validation_episodes=48,test_episodes=80,bank=sha(BASE / "bank.csv"),
                script=sha(ROOT / "check_step5_probe_sensitivity.py")))
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
