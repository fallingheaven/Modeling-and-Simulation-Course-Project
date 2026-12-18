"""Verify initial states, then score target-interval and encoder-only interventions."""
import argparse
import contextlib
import io

import numpy as np
import pandas as pd

from compare_step4_gpu import curve_metrics
from compare_step4_matrix import locate
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, BLOCKS, DEVICE, MATRIX, ROOT, SEED, SEEDS, WIDTH,
                                check, initial_state, new_buffer, read, rng_signature, sha, source)
from run_step5_controls import INTERVAL, TRANSFER, existing_init, folder, weights_hash
from step5_metrics import (SUMMARY, completed, equal_nested, fixed_eval, paired_stats,
                           same_model, valid_rewards)
from train import (ExperimentConfig, OFFICIAL_DATA, double_dqn_config, make_env_pair,
                   seed_everything)

OUT = SUMMARY / "controls"
OLD = dict(online1000="Online", mix1000="LORO-mix", **ARMS)
SOURCES = ["untrained", *ARMS]


def recreate(seed, mix):
    """Reproduce the Step 4 pre-fit ordering without any optimizer calls."""
    cfg = ExperimentConfig(seed=seed,device="cuda")
    seed_everything(seed)
    model = double_dqn_config(cfg,1000).create(device=DEVICE)
    episodes = load_mdp_dataset(ROOT / OFFICIAL_DATA).episodes[:10] if mix else []
    envs = make_env_pair(cfg,seed)
    try:
        model.build_with_env(envs[0])
        replay = new_buffer(envs[0],cfg)
        for ep in episodes:
            replay.append_episode(ep)
        net = model.impl.modules.q_funcs[0]
        return dict(raw_network_sha256=weights_hash(net), encoder_sha256=weights_hash(net.encoder),
                    head_sha256=weights_hash(net._fc), initial_rng_sha256=rng_signature(envs),
                    buffer_count=replay.transition_count)
    finally:
        for env in envs:
            env.close()


def verify_init(arm, seed, reference):
    path = folder(arm,seed)
    row = read(path / "provenance.json")
    config, fp = row["config"], row["fingerprint"]
    check(config == dict(arm=arm,seed=seed,blocks=BLOCKS if arm in INTERVAL else 1000,
                         target_update_interval=200,frozen=arm.startswith("freeze_"),
                         interval_control=arm in INTERVAL), "control identity")
    check(row["optimizer_empty"] and row["start_step"] == 0, "non-empty Adam")
    check(row["initial_model_sha256"] == sha(path / "models/b0.d3"), "initial model")
    for k in ["raw_network_sha256","head_sha256","initial_rng_sha256","buffer_count"]:
        check(row[k] == reference[k], f"reference mismatch {arm} {seed} {k}")
    if arm == "mix200":
        check(fp["dataset_sha256"] == sha(ROOT / OFFICIAL_DATA), "mixed dataset")
    raw = initial_state(path / "models/b0.d3")
    check(not raw["optim"]["state"] and equal_nested(raw["q_funcs"],raw["targ_q_funcs"]), "target sync")
    trained = arm in TRANSFER and arm != "freeze_untrained"
    original = existing_init(arm, seed)
    if original:
        check(original == ROOT / row["matched_archive"], "matched initial source")
        base = initial_state(original)
        for name,tensor in base["q_funcs"].items():
            if not trained or "._fc." in name:
                check(equal_nested(raw["q_funcs"][name],tensor), "common new parameters")
    if trained:
        origin = source(arm.split("_",1)[1],seed)[0] / "models/initial.d3"
        check(origin == ROOT / fp["encoder_source"] and sha(origin) == fp["source_sha256"], "origin")
        pretrained = initial_state(origin)["q_funcs"]
        for name,w in raw["q_funcs"].items():
            if "._encoder." in name:
                check(equal_nested(pretrained[name],w), "encoder not transferred")
        check(row["encoder_sha256"] != reference["encoder_sha256"], "same as initial")
    else:
        check(row["encoder_sha256"] == reference["encoder_sha256"], "untrained encoder")
    if row["buffer_count"] == 0:
        same_model(path / "models/b0.d3",path / "models/b1.d3")
    return {k:row[k] for k in ("raw_network_sha256","encoder_sha256","head_sha256","initial_rng_sha256",
                               "initial_model_sha256","buffer_count","matched_archive")}


def verify_snapshots(arm,seed,n):
    path = folder(arm, seed)
    raw = initial_state(path / "models/b0.d3")["q_funcs"]
    info = {}
    for j in ([10] if n == 10 else [10, 290, 1000] + ([BLOCKS] if n == BLOCKS else [])):
        file = path / f"models/b{j}.d3"
        current = initial_state(file)
        changed = {name for name,w in raw.items() if not equal_nested(current["q_funcs"][name], w)}
        frozen = arm.startswith("freeze_")
        check(any("._fc." in name for name in changed), "head unchanged")
        check(any("._encoder." in name for name in changed) != frozen, "encoder intervention")
        check(len(current["optim"]["state"]) == (2 if frozen else 6), "Adam parameter count")
        info[f"b{j}_sha256"] = sha(file)
    return info


def score(arm,seed,rewards,interval,horizon,terminal_block=None,fixed=None):
    values = valid_rewards(rewards[:horizon], horizon)
    stats = curve_metrics(values)
    time = stats["first_10avg_ge_-170"]
    if horizon < 500:
        stats["last_500_mean"] = None
    # Restricted time includes all non-hitters capped at the horizon.
    return dict(arm=arm, seed=seed, interval=interval, horizon=horizon,
                mean=values.mean(), restricted170=time or horizon, reached_170=time is not None,
                fixed64=fixed, fixed_block=terminal_block, **stats)


def old_rows():
    rows = []
    original = read(MATRIX / "sources.json")
    fixed = pd.read_csv(MATRIX / "per_seed.csv")
    for arm, label in OLD.items():
        for seed in SEEDS:
            p = locate(label,seed)[0]
            ref = original[f"{label}/{seed}"]
            check(sha(p / "curve_points.csv") == ref["curve_sha256"] and
                  sha(p / "models/round_01.d3") == ref["model_sha256"], "reference run")
            curve = pd.read_csv(p / "curve_points.csv")
            y = curve[curve.phase.eq("online")].reward.to_numpy()
            metric = fixed[(fixed.condition == label) & (fixed.seed == seed)].iloc[0]
            check(len(y) == metric.model_online_blocks and
                  y[:BLOCKS].sum() == metric.online_cumulative_return, "old budget")
            for n in (WIDTH,1000,2500,BLOCKS):
                rows.append(score(arm,seed,y,metric.target_update_interval,n,
                                  len(y) if n == BLOCKS else None,
                                  metric.fixed_start_successes if n == BLOCKS else None))
    return rows


def aggregate(df):
    group = df.groupby(["arm","horizon","interval"], sort=False)
    check(group.size().eq(len(SEEDS)).all() and group.seed.nunique().eq(len(SEEDS)).all(), "seed count")
    return group.agg(seeds=("seed","nunique"), avg_reward=("mean","mean"), sd_reward=("mean","std"),
                     avg_sum=("online_cumulative_return","mean"), sd_sum=("online_cumulative_return","std"),
                     avg_area=("learning_curve_area","mean"), reached_170=("reached_170","sum"),
                     restricted170=("restricted170","mean"), last100=("last_100_mean","mean"),
                     last500=("last_500_mean","mean"), evaluated_models=("fixed64","count"),
                     total_success=("fixed64",lambda x:x.sum(min_count=1)),
                     full_success=("fixed64",lambda x: (x == 64).sum() if x.notna().any() else None)).reset_index()


def pairs(df):
    targets = [("online200","online1000"),("mix200","mix1000"),("mix200","online200"),
               ("llm","online200"),("llm","mix200"),("random","online200"),("policy","online200")]
    for prefix in ("freeze","tune"):
        baseline = "freeze_untrained" if prefix=="freeze" else "online200"
        targets.extend([(prefix+"_"+a,baseline) for a in ARMS])
        targets.extend([(prefix+"_llm",prefix+"_"+a) for a in ["random","policy"]])
    targets.extend([("tune_"+a,"freeze_"+a) for a in ARMS])
    targets.extend([(a,"tune_"+a) for a in ARMS])
    data = []
    for a,b in targets:
        x = df[df.arm.eq(a)]
        y = df[df.arm.eq(b)]
        common = pd.merge(x,y,on=["seed","horizon"],validate="1:1")
        for r in common.itertuples():
            data.append(dict(candidate=a,control=b,horizon=r.horizon,seed=r.seed,
                             delta=r.mean_x-r.mean_y, sum_delta=r.online_cumulative_return_x-r.online_cumulative_return_y,
                             restricted_time_delta=r.restricted170_x-r.restricted170_y,
                             fixed_delta=r.fixed64_x-r.fixed64_y))
    result = pd.DataFrame(data)
    return result, paired_stats(result,["candidate","control","horizon"])


def main(phase):
    rows, fixed, audit = [], [], []
    pilot = phase == "pilot"
    arms = list(INTERVAL) if phase == "interval" else [*INTERVAL,*TRANSFER]
    if pilot:
        arms = ["online200","mix200","freeze_llm","tune_llm","freeze_untrained"]
    for seed in [SEED] if pilot else SEEDS:
        with contextlib.redirect_stdout(io.StringIO()):
            ref = {mixed:recreate(seed,mixed) for mixed in (True,False)}
        for arm in arms:
            path = folder(arm,seed)
            n = 10 if pilot else (BLOCKS if arm in INTERVAL else 1000)
            initial = verify_init(arm,seed,ref[arm == "mix200"])
            snapshots = verify_snapshots(arm,seed,n)
            print(seed,arm,"initialization and interventions verified",flush=True)
            if pilot:
                continue
            p,_ = completed(path,n,"online_scores.csv",f"models/b{n}.d3","run_step5_controls.py")
            df = pd.read_csv(path / "online_scores.csv")
            np.testing.assert_array_equal(df.block, np.arange(1,n+1))
            rewards = valid_rewards(df.reward,n)
            check(p["online_290"] == rewards[:WIDTH].sum() and rewards[0] == p["first_online"],
                  "control curve")
            audit.append(dict(arm=arm,seed=seed,**initial, **snapshots,curve_sha256=p["curve_sha256"],
                              checkpoint_sha256=p["checkpoint_sha256"]))
            for h in [WIDTH,1000] + ([2500,BLOCKS] if n == BLOCKS else []):
                f = fixed_eval(path / f"models/b{h}.d3",arm,seed)
                fixed.append(f.assign(block=h))
                rows.append(score(arm,seed,rewards,200,h,h,int(f.success.sum())))
    if pilot:
        return
    table = pd.DataFrame([*old_rows(),*rows])
    combined = aggregate(table)
    contrasts, summary = pairs(table)
    print(combined.to_string(index=False))
    out = OUT if phase == "all" else OUT / "interval_only"
    out.mkdir(exist_ok=True, parents=True)
    for name,frame in dict(by_seed=table,summary=combined,paired=contrasts,paired_summary=summary,
                           fixed_starts=pd.concat(fixed,ignore_index=True),sources=pd.DataFrame(audit)).items():
        atomic_csv(out / f"{name}.csv",frame)
    atomic_json(out / "audit.json",dict(phase=phase,runs=len(audit),fixed_starts=len(fixed)*64,
                input_fingerprint=sha(out / "sources.csv"), step4=sha(MATRIX / "sources.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["pilot","interval","all"])
    main(p.parse_args().phase)
