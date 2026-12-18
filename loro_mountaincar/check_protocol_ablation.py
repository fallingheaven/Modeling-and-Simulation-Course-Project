"""Re-score trained policies on common initial states and verify the 2x2 experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import d3rlpy
import gymnasium as gym
import pandas as pd
from d3rlpy.metrics import EnvironmentEvaluator

from experiment_state import atomic_csv
from train import evaluate_policy


RESULTS = Path(__file__).resolve().parent / "results"
ABLATION = RESULTS / "protocol_ablation"
HISTORY = {"continue_legacy": "author_sequential_3000_cpu",
           "reset_author": "author_protocol_3000_cpu"}
# Fixed before observing the four treatments. A fresh MountainCar reset per seed.
PROBE_SEEDS = range(100000, 100064)


def evaluate_frozen(path):
    algo = d3rlpy.load_learnable(str(path), device="cpu")
    env = gym.make("MountainCar-v0")
    rows = []
    try:
        for seed in PROBE_SEEDS:
            obs, _ = env.reset(seed=seed)
            start = peak = float(obs[0])
            reward_sum = 0.0
            actions = [0, 0, 0]
            while True:
                action = int(algo.predict(obs[None, :])[0])
                actions[action] += 1
                obs, reward, reached_goal, timed_out, _ = env.step(action)
                peak = max(peak, float(obs[0]))
                reward_sum += reward
                if reached_goal or timed_out:
                    break
            rows.append(dict(seed=seed, start=start, peak=peak, success=reached_goal,
                             reward=reward_sum, left=actions[0], coast=actions[1],
                             right=actions[2]))
    finally:
        env.close()
    return pd.DataFrame(rows)


def compare_evaluator_scores():
    model = ABLATION / "continue_legacy_42069/models/round_02.d3"
    algo = d3rlpy.load_learnable(str(model), device="cpu")
    separate, shared = (gym.make("MountainCar-v0") for _ in range(2))
    evaluator = EnvironmentEvaluator(shared, n_trials=1)
    rows = []
    try:
        for seed in PROBE_SEEDS:
            # Both scorers perform the next unseeded reset themselves.
            separate.reset(seed=seed)
            shared.reset(seed=seed)
            old = evaluate_policy(algo, separate, 200)
            new = evaluator(algo, dataset=None)
            rows.append(dict(seed_before_evaluator_reset=seed, legacy_score=old, author_score=new))
    finally:
        separate.close()
        shared.close()
    comparison = pd.DataFrame(rows)
    atomic_csv(ABLATION / "matched_evaluator_scores.csv", comparison)
    print("Matched scores:", int(comparison.legacy_score.eq(comparison.author_score).sum()),
          "of", len(comparison), "with", int((comparison.legacy_score > -200).sum()), "early arrivals")


def first_round_components():
    rows = []
    for stage in ("continue", "reset"):
        stage_protocol = "author" if stage == "reset" else "legacy"
        for scope in ("separate", "training"):
            for draws in (False, True):
                mixed = (scope == "training") != draws
                evaluator = "author" if draws else "legacy"
                if mixed:
                    label = f"{stage_protocol}_{scope}_mixed"
                elif evaluator == stage_protocol:
                    label = stage_protocol
                else:
                    label = f"{stage_protocol}_eval_{evaluator}"
                frame = pd.read_csv(ABLATION / f"training_trace_{label}.csv")
                assert frame.block.tolist() == list(range(1, 291))
                assert frame[["train_left", "train_coast", "train_right"]].sum(axis=1).eq(200).all()
                rewards = frame.evaluation_reward
                goals = int(frame.train_goals.sum())
                first_goal = frame.loc[frame.train_goals > 0, "block"].min()
                if not mixed:
                    primary = pd.read_csv(ABLATION / f"{stage}_{evaluator}_42069" / "curve_points.csv")
                    primary = primary.query("run == 0 and phase == 'online'").reward
                    assert rewards.tolist() == primary.tolist()
                assert len(rewards) == 290 and rewards.between(-200, -1).all()
                rows.append(dict(online_rng=stage, eval_env=scope, eval_numpy_draw=draws,
                                 online_return=rewards.sum(), improved=int((rewards > -200).sum()),
                                 train_goals=goals, first_train_goal_block=first_goal))
    components = pd.DataFrame(rows)
    atomic_csv(ABLATION / "first_round_components_42069.csv", components)
    print(components.to_string(index=False))


def summarize(seed):
    records = []
    probes = []
    initial_hashes = set()
    training_settings = []
    for stage in ("continue", "reset"):
        for evaluator in ("legacy", "author"):
            condition = f"{stage}_{evaluator}"
            folder = ABLATION / f"{condition}_{seed}"
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            cfg = meta["config"]
            assert (cfg["protocol"], meta["online_reseed"], cfg["seed"], cfg["runs"],
                    meta["completed_rounds"]) == (evaluator, stage == "reset", seed, 5, 5)
            assert cfg["pretrain_steps"] == 3000 and not cfg["independent_seeds"]
            initial_hashes.add(meta["pretrained_sha256"])
            training_settings.append(({k: v for k, v in cfg.items()
                                       if k not in ("output_dir", "protocol")}, meta["fingerprint"]))
            curves = pd.read_csv(folder / "curve_points.csv").sort_values(["run", "episode"])
            assert curves["run"].tolist() == [i for i in range(5) for _ in range(300)]
            assert curves.episode.tolist() == list(range(1, 301)) * 5
            assert curves.phase.tolist() == (["llm"] * 10 + ["online"] * 290) * 5
            assert curves.reward.between(-200, -1).all()
            if seed == 42069 and condition in HISTORY:
                old = pd.read_csv(RESULTS / HISTORY[condition] / "curve_points.csv")
                keys = ["run", "episode", "phase", "reward"]
                pd.testing.assert_frame_equal(curves[keys].reset_index(drop=True),
                                              old.sort_values(keys[:2])[keys].reset_index(drop=True))
            for run, frame in curves.groupby("run"):
                online = frame[frame.phase == "online"]
                improved = online[online.reward > -200]
                model = folder / "models" / f"round_{run + 1:02d}.d3"
                probe = evaluate_frozen(model)
                probe["condition"] = condition
                probe["round"] = run + 1
                probe["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
                probes.append(probe)
                records.append(dict(condition=condition, round=run + 1,
                                    cumulative_return=frame.reward.sum(),
                                    improved_evaluations=len(improved),
                                    fixed_start_successes=int(probe.success.sum()),
                                    fixed_start_mean_return=probe.reward.mean(),
                                    first_improved_online=int(improved.episode.iloc[0]) - 10
                                    if len(improved) else None))
    assert len(initial_hashes) == 1
    assert all(item == training_settings[0] for item in training_settings)
    per_round = pd.DataFrame(records)
    by_start = pd.concat(probes, ignore_index=True)
    assert by_start.groupby("seed").start.nunique().eq(1).all()
    totals = per_round.groupby("condition").agg(
        mean_cumulative_return=("cumulative_return", "mean"),
        improved_evaluations=("improved_evaluations", "sum"))
    final_probes = by_start[by_start["round"] == 5]
    totals = totals.join(final_probes.groupby("condition").agg(
        fixed_start_trials=("seed", "size"), fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"), fixed_start_mean_peak=("peak", "mean")))
    atomic_csv(ABLATION / f"rounds_{seed}.csv", per_round)
    atomic_csv(ABLATION / f"fixed_starts_{seed}.csv", by_start)
    atomic_csv(ABLATION / f"summary_{seed}.csv", totals.reset_index())
    print(totals.to_string())
    if seed == 42069:
        initial_dir = RESULTS.parent / ".runs/protocol_ablation/reset_author_42069/d3rlpy_logs"
        initial_path, = initial_dir.glob("DoubleDQN_*/model_3000.d3")
        assert hashlib.sha256(initial_path.read_bytes()).hexdigest() in initial_hashes
        columns = ["seed", "start", "peak", "success", "reward", "left", "coast", "right"]
        initial = evaluate_frozen(initial_path)
        initial["policy"] = "before_online"
        stages = [initial]
        for index in (1, 5):
            reference = by_start[(by_start.condition == "reset_author") & (by_start["round"] == index)]
            stages.append(reference[columns].assign(policy=f"new_round_{index}"))
        atomic_csv(ABLATION / "historical_fixed_starts.csv", pd.concat(stages, ignore_index=True))
        first_round_components()
        compare_evaluator_scores()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42069)
    summarize(parser.parse_args().seed)
