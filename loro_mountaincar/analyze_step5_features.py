"""Read-only GPU probes of the archived MountainCar DDQN encoders.

Run 'core' for the archive and 'early' after completing the short trajectories.
No gradients, DDQN fitting, policy data recollection or checkpoint edits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_pretrain_repeats import fixed_start_results
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_json, atomic_csv
from run_gpu_ablation import prepare_transition_data
from run_step5_boundary import (ARMS, BLOCKS, MATRIX, ROOT, SEED, SEEDS, WIDTH,
                                check, initial_state, read, sha, source)
from run_step5_controls import fresh, weights_hash
from run_step5_short import location
from step5_probes import OUT, TARGETS, RIDGE, Probes, coverage, make_bank
from train import ExperimentConfig

PRETRAIN_STEPS = range(200, 3001, 200)
STAGES = ("core", "early")


def logs(path):
    base = ROOT / ".runs/gpu_resumable" / path.name / "d3rlpy_logs"
    expected = sha(path / "models/initial.d3")
    valid = [p.parent for p in sorted(base.glob("*/model_3000.d3")) if sha(p) == expected]
    check(bool(valid), f"No log matches {path}")
    # Duplicate matching logs are never counted as extra training runs.
    for step in PRETRAIN_STEPS:
        hashes = {sha(p / f"model_{step}.d3") for p in valid}
        check(len(hashes) == 1, f"ambiguous archived checkpoints at {step} in {path}")
    return valid[-1], len(valid)


def model_steps(state):
    steps = {int(x["step"].item()) for x in state["optim"]["state"].values()}
    check(len(steps) == 1, "inconsistent optimizer steps")
    return steps.pop()


def checkpoints(stage, arm, seed, original):
    if stage == "core":
        log, n = logs(original)
        for step in PRETRAIN_STEPS:
            yield "offline", step, 0, 0, log / f"model_{step}.d3", n
        yield "long", 3000, 1, BLOCKS, original / "models/round_01.d3", 1
    else:
        for segment in range(1, 6):
            base = location(arm, seed, segment)
            provenance = read(base / "provenance.json")
            progress = read(base / "progress.json")
            check(progress["status"] == "complete" and progress["completed"] == WIDTH,
                  "incomplete short run")
            check(provenance["fingerprint"]["initial_sha256"] == sha(original / "models/initial.d3"),
                  "short model source")
            check(progress["model_sha256"] == sha(base / f"models/b{WIDTH}.d3"), "short model hash")
            for i in ([10, 50, 100, 200, WIDTH] if segment == 1 else [WIDTH]):
                yield "short", 3000, segment, i, base / f"models/b{i}.d3", 1


def raw_features(probes):
    raw = probes.states.astype(np.float64)
    x, v = raw.T
    expanded = np.column_stack((raw, x*x, x*v, v*v))
    return pd.DataFrame([dict(input=label, **probes.ridge(z))
                         for label, z in [("raw", raw), ("quadratic", expanded)]])


def get_data(original, meta, cfg, probes):
    # On-policy corpora are read from disk. Random actions are regenerated from
    # the archive seed. The joint s, s', action, reward, terminal hash must match.
    _, rewards, corpus = prepare_transition_data(cfg, cfg.method, SEED, resume=True)
    key = transition_corpus_sha256(corpus)
    check(key == meta["fingerprint"]["transition_corpus_sha256"], f"corpus {original}")
    np.testing.assert_array_equal(rewards, [-200.] * 10)
    return dict(corpus_sha256=key, **coverage(corpus, probes.frame))


def check_actions(model, probes, q):
    pred = model.predict(probes.states)
    np.testing.assert_array_equal(q.argmax(1), pred)


def evaluate_starts(model, arm, seed, phase, step, segment, block):
    if phase == "long":
        raw = pd.read_csv(MATRIX / "fixed_starts.csv")
        fixed = raw[(raw.training_seed == seed) & (raw.run == ARMS[arm])].copy()
        check(len(fixed) == 64, "archived evaluation")
    else:
        fixed = fixed_start_results(model, arm)
    return fixed.drop(columns="run").rename(columns={"seed": "eval_seed"}).assign(
        training_seed=seed, arm=arm, phase=phase, pretrain_step=step, segment=segment, block=block)


def analyze(stage, fixed=True):
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=True)
    bank = make_bank()
    probes = Probes(bank)
    if stage == "core":
        atomic_csv(OUT / "bank.csv", bank)
        atomic_csv(OUT / "raw.csv", raw_features(probes))
    else:
        check((OUT / "bank.csv").read_text(encoding="utf-8").splitlines() ==
              bank.to_csv(index=False).splitlines(), "inconsistent state bank")
    metrics, decisions, fixed_rows, cover, archive, projections = [], [], [], [], [], []
    acts = {}
    for seed in SEEDS:
        model, envs = fresh(ExperimentConfig(seed=seed, device="cuda"))
        for env in envs:
            env.close()
        base = probes.extract(model)
        raw_hash = weights_hash(model.impl.modules.q_funcs[0])
        for arm in ["untrained", *ARMS] if stage == "core" else ARMS:
            if arm == "untrained":
                items = [("untrained", 0, 0, 0, None, 0)]
            else:
                orig, meta, cfg = source(arm, seed)
                if stage == "core":
                    cover.append(dict(arm=arm, seed=seed, **get_data(orig, meta, cfg, probes)))
                items = checkpoints(stage, arm, seed, orig)
            print(stage, seed, arm, flush=True)
            for phase, step, segment, block, path, nlogs in items:
                grad = 0
                if path:
                    state = initial_state(path)
                    grad = model_steps(state)
                    if phase == "offline":
                        check(grad == step, "offline checkpoint step")
                    else:
                        check(grad > step, "online optimizer step")
                    model.impl.modules.q_funcs.load_state_dict(state["q_funcs"])
                h1, h2, q = probes.extract(model) if path else base
                info = dict(arm=arm, seed=seed, phase=phase, pretrain_step=step,
                            segment=segment, block=block, grad_step=grad)
                named = phase != "offline" or step == 3000
                if named:
                    check_actions(model, probes, q)
                archive.append(dict(**info, path=path.relative_to(ROOT).as_posix() if path else "",
                                    matching_logs=nlogs, model_sha256=sha(path) if path else "",
                                    network_sha256=weights_hash(model.impl.modules.q_funcs[0]),
                                    raw_network_sha256=raw_hash))
                for i, h in enumerate([h1, h2]):
                    geometry, coords = probes.geometry(h, base[i])
                    metrics.append(dict(**info, layer=i+1, **probes.ridge(h), **geometry))
                    if i == 1 and named and seed == SEED and stage == "core":
                        projections.append(pd.DataFrame(coords, columns=["PC1", "PC2"]).assign(
                            bank_id=np.flatnonzero(probes.test), action=q[probes.test].argmax(1), **info))
                a = q[probes.test].argmax(1)
                agreement = float((a == base[2][probes.test].argmax(1)).mean())
                decisions.append(dict(**info, agreement_untrained=agreement, **probes.q_metrics(q)))
                if named:
                    acts[f"{arm}_{seed}_{phase}_{segment}_{block}"] = a.astype("int8")
                if fixed and named and (stage == "core" or (block == WIDTH and segment in (1, 5))):
                    fixed_rows.append(evaluate_starts(model, arm, seed, phase, step, segment, block))
    df = pd.DataFrame(metrics)
    group = ["arm", "phase", "pretrain_step", "segment", "block"]
    dq = pd.DataFrame(decisions)
    for name, data, extra in [("probe", df, ["layer"]), ("policy", dq, [])]:
        g = data.groupby(group+extra)
        check(g.seed.nunique().eq(len(SEEDS)).all() and g.size().eq(len(SEEDS)).all(), "seed balance")
        check(np.isfinite(data.select_dtypes("number")).all().all(), "non-finite probe")
        atomic_csv(out / f"{name}_by_seed.csv", data)
        atomic_csv(out / f"{name}_means.csv", g.mean(numeric_only=True).drop(columns="seed").reset_index())
    atomic_csv(out / "models.csv", pd.DataFrame(archive))
    if projections:
        atomic_csv(out / "projection.csv", pd.concat(projections, ignore_index=True))
    if fixed_rows:
        fixed_df = pd.concat(fixed_rows, ignore_index=True)
        atomic_csv(out / "fixed_starts.csv", fixed_df)
        agg = fixed_df.groupby(group + ["training_seed"]).agg(
            successes=("success", "sum"), trials=("success", "size"), mean_reward=("reward", "mean"),
            mean_peak=("peak", "mean"), left=("left", "sum"), coast=("coast", "sum"), right=("right", "sum"))
        check(agg.trials.eq(64).all(), "fixed trials")
        atomic_csv(out / "fixed_by_seed.csv", agg.reset_index())
    if cover:
        atomic_csv(out / "coverage.csv", pd.DataFrame(cover))
    np.savez_compressed(out / "greedy_actions.npz", bank_id=np.flatnonzero(probes.test), **acts)
    atomic_json(out / "audit.json", dict(
        stage=stage, targets=list(TARGETS), seeds=list(SEEDS), model_count=len(dq),
        records=len(bank), episodes=int(bank.episode_seed.nunique()), ridge_grid=RIDGE.tolist(),
        bank_sha256=sha(OUT / "bank.csv"), archive_sha256=sha(out / "models.csv"),
        fixed_evaluations=sum(map(len, fixed_rows)), scripts={p.name: sha(p) for p in
            (Path(__file__), ROOT / "step5_probes.py")}))
    print(f"{out.name}: {len(dq)} models, {len(df)} layers", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    analyze(p.parse_args().stage)
