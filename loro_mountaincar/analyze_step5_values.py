"""Calibration audit of local DDQN snapshots on actual evaluation starts.

The public DDQN predict and predict_value methods are used one observation at a
time to match the original fixed-start evaluation. This analysis does not train.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from compare_step4_gpu import CONTROL, RESULTS
from compare_step4_matrix import locate
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, BASE, BLOCKS, DEVICE, MATRIX, ROOT, SEED, SEEDS,
                                check, enforce_environment, read, sha, source, workdir)
from run_step5_controls import INTERVAL, TRANSFER, folder
from run_step5_short import location
from step5_metrics import SUMMARY, fixed_eval, valid_rewards
from train import ExperimentConfig, load_pretrained_ddqn

OUT = SUMMARY / "values"
BASELINES = {**ARMS, "online": "Online", "mix": "LORO-mix"}
GAMMA = .99


def observed_return(reward, gamma=GAMMA):
    return np.expm1(-np.asarray(reward, float) * np.log(gamma)) / (1.-gamma)


def query(path, starts, single):
    model = load_pretrained_ddqn(path, DEVICE)
    check(model.config.gamma == GAMMA and model.config.reward_scaler is None and
          model.impl.device == DEVICE, "invalid Q configuration")
    states = np.column_stack((starts, np.zeros_like(starts))).astype("float32")
    def ask(x):
        a = model.predict(x)
        return np.column_stack((a, model.predict_value(x, a)))
    values = np.concatenate([ask(x[None]) for x in states]) if single else ask(states)
    check(np.isfinite(values).all(), "nonfinite Q")
    return values[:, 0].astype(int), values[:, 1]


def archive():
    original = read(MATRIX / "sources.json")
    fixed_df = pd.read_csv(MATRIX / "fixed_starts.csv")
    offline = pd.read_csv(BASE / "features/core/fixed_starts.csv")
    standard_df = pd.read_csv(RESULTS / "comparisons/transition_matrix_5seed/per_seed.csv")
    for seed in SEEDS:
        for arm, label in BASELINES.items():
            p = locate(label, seed)[0] / "models/round_01.d3"
            check(sha(p) == original[f"{label}/{seed}"]["model_sha256"], "archive hash")
            table = fixed_df[(fixed_df.training_seed == seed) & (fixed_df.run == label)]
            length = 6000 if seed == SEED and arm in ("online", "mix") else BLOCKS
            yield arm, seed, "long", 1, length, p, table
            if arm in ARMS:
                initial = p.parent / "initial.d3"
                ref = offline[(offline.training_seed == seed) & (offline.arm == arm) &
                              (offline.phase == "offline")].rename(columns={"eval_seed":"seed"})
                yield arm, seed, "offline", 0, 0, initial, ref
        for arm in ("llm", "random"):
            root = CONTROL if seed == SEED else RESULTS / "gpu_transition_ablation_controlled_5seed"
            original_path = root / f"{arm}_standard__seed{seed}"
            p = original_path / "models/round_01.d3"
            meta = read(original_path / "metadata.json")
            check(sha(p) == meta["model_sha256"] and meta["fingerprint"]["transition_format"] ==
                  "standard", "standard hash")
            table = fixed_eval(p, arm, seed)
            control = ARMS[arm] + "-standard"
            score = standard_df[(standard_df.condition == control) & (standard_df.seed == seed)]
            check(table.success.sum() == score.fixed_start_successes.item(), "standard evaluation")
            yield arm, seed, "standard", 1, BLOCKS, p, table


def later():
    fixed = pd.read_csv(SUMMARY / "boundaries/fixed_starts_42069.csv")
    for arm in ARMS:
        for k in range(2, 6):
            path = workdir(arm, SEED, k, "carry") / "models/b5990.d3"
            table = fixed[(fixed.run == arm) & (fixed.segment == k)]
            yield arm, SEED, "long", k, BLOCKS, path, table


def controls():
    for seed in SEEDS:
        for arm in [*TRANSFER, *INTERVAL]:
            for n in ([1000, BLOCKS] if arm in INTERVAL else [1000]):
                p = folder(arm, seed) / f"models/b{n}.d3"
                yield arm, seed, "control", 1, n, p, fixed_eval(p, arm, seed)


def short():
    fixed = pd.read_csv(BASE / "features/early/fixed_starts.csv").rename(columns={"eval_seed":"seed"})
    for seed in SEEDS:
        for arm in ARMS:
            for k in (1,5):
                table = fixed[(fixed.arm == arm) & (fixed.segment == k) & (fixed.training_seed == seed)]
                yield arm, seed, "short", k, 290, location(arm, seed, k) / "models/b290.d3", table


def snapshot_rows(items):
    for arm, seed, stage, segment, block, p, table in items:
        ordered = table.sort_values("seed")
        np.testing.assert_array_equal(ordered.seed, np.arange(100000, 100064))
        if "model_sha256" in ordered:
            check((ordered.model_sha256 == sha(p)).all(), "evaluated model mismatch")
        rewards = valid_rewards(ordered.reward, 64)
        discounted = observed_return(rewards)
        a, q = query(p, ordered.start.to_numpy(), single=True)
        yield pd.DataFrame(dict(arm=arm, training_seed=seed, stage=stage, segment=segment, block=block,
                                eval_seed=ordered.seed.to_numpy(), position=ordered.start.to_numpy(),
                                action=a, q=q, positive=q>0., above_bound=q>-1., below_bound=q < -100.0001,
                                reward=rewards, success=ordered.success.to_numpy(), discounted=discounted,
                                abs_error=np.abs(q-discounted), model_sha256=sha(p)))


def main(stage):
    enforce_environment(ExperimentConfig(device="cuda"))
    OUT.mkdir(exist_ok=True, parents=True)
    df = pd.concat(snapshot_rows(STAGES[stage]()), ignore_index=True)
    agg = df.groupby(["stage","arm","training_seed","segment","block"], sort=False).agg(
        reached_goal=("success","sum"), mean_return=("reward","mean"), mean_discounted=("discounted","mean"),
        mean_q=("q","mean"), median_q=("q","median"), max_q=("q","max"), min_q=("q","min"),
        positive=("positive","sum"), above_bound=("above_bound","sum"), below_bound=("below_bound","sum"),
        mean_abs_error=("abs_error","mean"), model_sha256=("model_sha256","first")).reset_index()
    print(agg.groupby(["stage","arm","block"]).agg(models=("arm","size"), success=("reached_goal","sum"),
          positive=("positive","sum"), median_q=("median_q","median")).round(2).to_string())
    atomic_csv(OUT / f"{stage}_starts.csv", df)
    atomic_csv(OUT / f"{stage}_models.csv", agg)
    atomic_json(OUT / f"{stage}_audit.json", dict(gamma=GAMMA, models=len(agg), total_starts=len(df),
                source=sha(ROOT / "analyze_step5_values.py"), starts_sha256=sha(OUT / f"{stage}_starts.csv")))


STAGES = dict(archive=archive, later=later, controls=controls, short=short)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    main(p.parse_args().stage)
