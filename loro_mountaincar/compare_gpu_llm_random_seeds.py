"""Compare GPU LLM and random-data pretraining across seeds 42069-42073."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_pretrain_repeats import fixed_start_results
from experiment_state import atomic_csv, atomic_json
from train import load_pretrained_ddqn


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/comparisons/gpu_llm_vs_random_5seed"
SEEDS = (42069, 42070, 42071, 42072, 42073)
BLOCKS = 5990
PREFIX = 10
OFFLINE_STEPS = 3000
SPECS = {
    "LLM pretrain": ("llm_pretrain", "loro", "llm"),
    "Random pretrain": ("random_pretrain", "random-pretrain", "random-pretrain"),
}


def run_path(condition, seed):
    if seed == 42069:
        base = ROOT / "results/gpu_ablation_6000"
    else:
        base = ROOT / "results/gpu_ablation_6000_resumable"
    return base / f"{condition}__seed{seed}"


def read_run(condition, method, prefix, seed):
    directory = run_path(condition, seed)
    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    curves = pd.read_csv(directory / "curve_points.csv")
    config = metadata["config"]
    if metadata["status"] != "complete":
        raise ValueError(f"{condition} {seed}: incomplete")
    if config["method"] != method or config["seed"] != seed:
        raise ValueError(f"{condition} {seed}: metadata mismatch")
    resolved = metadata.get("resolved_device") or metadata.get(
        "fingerprint", {}
    ).get("resolved_device")
    if resolved != "cuda:0":
        raise ValueError(f"{condition} {seed}: not GPU")
    if (config["pretrain_steps"], config["pretrain_episodes"], config["episodes"]) != (
        OFFLINE_STEPS, PREFIX, PREFIX + BLOCKS
    ):
        raise ValueError(f"{condition} {seed}: offline or display budget mismatch")
    if (len(curves) != PREFIX + BLOCKS or not curves.method.eq(method).all()
            or not curves.seed.eq(seed).all() or not curves.phase.iloc[:PREFIX].eq(prefix).all()
            or not curves.phase.iloc[PREFIX:].eq("online").all()):
        raise ValueError(f"{condition} {seed}: wrong prefix or online rows")
    # The two archived runners start counting online episodes at 11 and 1.
    online = curves.iloc[PREFIX:].copy()
    start = online.episode.iloc[0]
    if start not in (1, PREFIX + 1) or not np.array_equal(
        online.episode, np.arange(start, start + BLOCKS)
    ):
        raise ValueError(f"{condition} {seed}: nonconsecutive online blocks")
    model_path = directory / "models/round_01.d3"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return metadata, curves, online, model_path


def audit_budgets():
    """Cross-check the historical report without rewriting it or fitting a model."""
    from analyze_step5_features import model_steps
    from run_step5_boundary import MATRIX, initial_state, read, sha
    from step5_metrics import SUMMARY, check, equal_nested

    archive = pd.read_csv(DEFAULT_OUT / "curves.csv")
    totals = pd.read_csv(DEFAULT_OUT / "per_seed.csv")
    n = len(SEEDS) * len(SPECS)
    check(len(archive) == n * BLOCKS and len(totals) == n, "archived table lengths")
    sources = read(MATRIX / "sources.json")
    rows = []
    for label, (name, method, prefix) in SPECS.items():
        for seed in SEEDS:
            meta, frame, online, path = read_run(name, method, prefix, seed)
            cfg = meta["config"]
            folder = path.parent.parent
            old = archive[(archive.condition == label) & (archive.seed == seed)]
            np.testing.assert_array_equal(old.block, np.arange(1, BLOCKS + 1))
            np.testing.assert_array_equal(old.reward, online.reward)
            total = totals[(totals.condition == label) & (totals.seed == seed)]
            check(total.online_cumulative_return.item() == online.reward.sum(), "total reward")
            # Empty FIFO, 256-sample batch. The first 258 interactions do not update.
            check(cfg["batch_size"] == 256 and cfg["max_episode_len"] == 200, "batch/length")
            init_path = folder / "models/initial.d3"
            init = initial_state(init_path) if init_path.is_file() else None
            final = initial_state(path)
            online_steps = BLOCKS * 200 - 258
            check(model_steps(final) == cfg["pretrain_steps"] + online_steps, "final Adam")
            if init is not None:
                check(model_steps(init) == cfg["pretrain_steps"], "initial Adam")
            elif (name, seed) != ("random_pretrain", 42069):
                raise FileNotFoundError(init_path)

            # Compare actual tensors. Serialization differences can change a .d3 file hash.
            source = sources[f"{label.split()[0]}/{seed}"]
            ref = ROOT / source["directory"]
            check(source["fingerprint"]["transition_format"] == "author_shift", "reference")
            check(sha(ref / "curve_points.csv") == source["curve_sha256"], "reference curve")
            check(sha(ref / "models/round_01.d3") == source["model_sha256"], "reference model")
            points = pd.read_csv(ref / "curve_points.csv")
            rewards = points.loc[points.phase == "online", "reward"].to_numpy()
            check(len(rewards) == BLOCKS, "reference length")
            # The first timing A/B was run only for 42069, before the RNG reset control.
            screen_path, screen_model, screen_scores = "", "", ""
            if seed == SEEDS[0]:
                arm = label.split()[0].lower()
                screen = ROOT / "results/gpu_transition_ablation_6000" / f"{arm}_author_shift__seed{seed}"
                rec = read(screen / "metadata.json")
                fp = rec["fingerprint"]
                check(rec["status"] == "complete" and rec["config"]["seed"] == seed
                      and fp["transition_format"] == "author_shift"
                      and fp["transition_corpus_sha256"] == source["fingerprint"]["transition_corpus_sha256"],
                      "first screen corpus")
                end = screen / "models/round_01.d3"
                check(sha(end) == rec["model_sha256"], "first screen model")
                screen_path = screen.relative_to(ROOT).as_posix()
                screen_model = equal_nested(final, initial_state(end))
                raw = pd.read_csv(screen / "curve_points.csv")
                q = raw.loc[raw.phase == "online", "reward"]
                check(len(q) == BLOCKS and q.sum() == rec["online_cumulative_return"], "screen returns")
                screen_scores = np.array_equal(q, online.reward)
            rows.append(dict(
                condition=label, seed=seed, directory=folder.relative_to(ROOT).as_posix(),
                pretrain_steps=cfg["pretrain_steps"], collection_points=cfg["pretrain_episodes"],
                online_blocks=len(online), curve_points=len(frame),
                initial_adam_steps=model_steps(init) if init is not None else "",
                online_updates=online_steps, final_adam_steps=model_steps(final),
                archived_reward_matches=len(old), online_cumulative_return=online.reward.sum(),
                step4_reference=source["directory"],
                same_initial_state=equal_nested(init, initial_state(ref / "models/initial.d3"))
                    if init is not None else "",
                same_final_state=equal_nested(final, initial_state(ref / "models/round_01.d3")),
                same_online_rewards=np.array_equal(rewards, online.reward),
                dec04_screen=screen_path, dec04_same_final_state=screen_model,
                dec04_same_online_rewards=screen_scores,
                metadata_sha256=sha(folder / "metadata.json"),
                curve_sha256=sha(folder / "curve_points.csv"), final_sha256=sha(path),
            ))
    out = SUMMARY / "legacy/budgets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(out, pd.DataFrame(rows))
    print(f"Verified {len(rows)} runs and {len(archive)} rewards. Wrote {out}")


def metrics(online, model_path):
    rewards = online.reward.to_numpy()
    rolling_10 = pd.Series(rewards).rolling(10, min_periods=10).mean()
    rolling_50 = pd.Series(rewards).rolling(50, min_periods=50).mean()

    def crossing(values, threshold):
        indices = np.flatnonzero(values >= threshold)
        return int(indices[0] + 1) if indices.size else BLOCKS

    model = load_pretrained_ddqn(model_path, "cuda:0")
    fixed = fixed_start_results(model, "policy")
    return {
        "online_cumulative_return": float(rewards.sum()),
        "first_improved": (
            int(np.flatnonzero(rewards > -200)[0] + 1)
            if np.any(rewards > -200) else None
        ),
        "first_10avg_ge_-170": crossing(rolling_10.to_numpy(), -170),
        "first_50avg_ge_-150": crossing(rolling_50.to_numpy(), -150),
        "learning_curve_area": float(np.maximum(rewards + 200, 0).sum()),
        "last_100_mean": float(rewards[-100:].mean()),
        "last_500_mean": float(rewards[-500:].mean()),
        "fixed_start_successes": int(fixed.success.sum()),
        "fixed_start_trials": len(fixed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--audit-budgets", action="store_true",
                        help="Check old budgets and Step 4 overlap. Write only analysis/legacy/budgets.csv.")
    args = parser.parse_args()
    if args.audit_budgets:
        if args.update or args.output_dir != DEFAULT_OUT:
            parser.error("--audit-budgets cannot be combined with report output flags")
        audit_budgets()
        return
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.update:
        raise FileExistsError(f"Nonempty output directory: {out}")

    rows, curves = [], []
    for label, (name, method, prefix) in SPECS.items():
        for seed in SEEDS:
            _, frame, online, model_path = read_run(
                name, method, prefix, seed
            )
            rows.append(
                {
                    "condition": label,
                    "seed": seed,
                    **metrics(online, model_path),
                }
            )
            curves.append(
                online.assign(condition=label, seed=seed, block=np.arange(1, BLOCKS + 1))
            )
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby("condition", as_index=False).agg(
        seeds=("seed", "nunique"),
        cumulative_return_mean=("online_cumulative_return", "mean"),
        cumulative_return_sample_std=("online_cumulative_return", "std"),
        learning_curve_area_mean=("learning_curve_area", "mean"),
        learning_curve_area_sample_std=("learning_curve_area", "std"),
        last_100_mean=("last_100_mean", "mean"),
        last_500_mean=("last_500_mean", "mean"),
        fixed_start_successes=("fixed_start_successes", "sum"),
        fixed_start_trials=("fixed_start_trials", "sum"),
        **{
            "reached_-170": (
                "first_10avg_ge_-170",
                lambda x: int((x < BLOCKS).sum()),
            ),
            "reached_-150": (
                "first_50avg_ge_-150",
                lambda x: int((x < BLOCKS).sum()),
            ),
        },
    )
    llm = per_seed[per_seed.condition == "LLM pretrain"].set_index("seed")
    random = per_seed[per_seed.condition == "Random pretrain"].set_index("seed")
    paired = pd.DataFrame(
        {
            "seed": list(SEEDS),
            "llm_cumulative_return": llm.online_cumulative_return,
            "random_cumulative_return": random.online_cumulative_return,
            "difference_llm_minus_random": (
                llm.online_cumulative_return - random.online_cumulative_return
            ),
            "llm_time_to_-170": llm["first_10avg_ge_-170"],
            "random_time_to_-170": random["first_10avg_ge_-170"],
            "difference_time_llm_minus_random": (
                llm["first_10avg_ge_-170"] - random["first_10avg_ge_-170"]
            ),
            "llm_curve_area": llm.learning_curve_area,
            "random_curve_area": random.learning_curve_area,
            "difference_area_llm_minus_random": (
                llm.learning_curve_area - random.learning_curve_area
            ),
            "llm_fixed_start_successes": llm.fixed_start_successes,
            "random_fixed_start_successes": random.fixed_start_successes,
        }
    ).reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "per_seed.csv", per_seed)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_differences.csv", paired)
    atomic_csv(out / "curves.csv", pd.concat(curves, ignore_index=True))
    atomic_json(
        out / "summary.json",
        {
            "protocol": "v2.0 GPU-only",
            "seeds": list(SEEDS),
            "conditions": summary.to_dict(orient="records"),
            "paired_differences": paired.to_dict(orient="records"),
        },
    )

    colors = {"LLM pretrain": "#176a8f", "Random pretrain": "#c45b22"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in SPECS:
        selected = per_seed[per_seed.condition == label]
        axes[0].scatter(
            selected.seed.astype(str),
            selected.online_cumulative_return,
            label=label,
            color=colors[label],
            s=55,
        )
        frame = pd.concat(
            [item for item in curves if item.condition.iloc[0] == label],
            ignore_index=True,
        )
        mean_curve = frame.groupby("block").reward.mean().rolling(
            50, min_periods=1
        ).mean()
        axes[1].plot(mean_curve.index, mean_curve, label=label, color=colors[label])
    axes[0].set(xlabel="Seed", ylabel="Cumulative return", title="Five-seed return")
    axes[1].set(
        xlabel="Online block",
        ylabel="Reward (50-block moving mean)",
        title="Mean across five seeds",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "gpu_llm_vs_random_5seed.png", dpi=160)
    plt.close(fig)

    seed_lines = []
    for _, row in per_seed.iterrows():
        seed_lines.append(
            f"| {row['condition']} | {int(row['seed'])} | "
            f"{row['online_cumulative_return']:.1f} | "
            f"{int(row['first_10avg_ge_-170'])} | "
            f"{row['learning_curve_area']:.0f} | "
            f"{row['last_500_mean']:.2f} | "
            f"{int(row['fixed_start_successes'])}/64 |"
        )
    summary_lines = []
    for _, row in summary.iterrows():
        summary_lines.append(
            f"| {row['condition']} | {row['cumulative_return_mean']:.1f} | "
            f"{row['cumulative_return_sample_std']:.1f} | "
            f"{int(row['reached_-170'])}/5 | "
            f"{row['learning_curve_area_mean']:.0f} | "
            f"{row['last_500_mean']:.2f} | "
            f"{int(row['fixed_start_successes'])}/"
            f"{int(row['fixed_start_trials'])} |"
        )
    positive = int((paired["difference_llm_minus_random"] > 0).sum())
    report = f"""# GPU-only 五 seed：LLM vs Random 数据

更新日期：2026-12-03

所有条件均在 `cuda:0` 上用前 {PREFIX} 局数据做 {OFFLINE_STEPS:,} 次离线更新。
每组曲线的 {PREFIX + BLOCKS:,} 个点包括 {PREFIX} 个采集回报和 {BLOCKS:,} 个在线回报。
Gym 环境模拟在 CPU，DDQN 训练在 GPU。

## 条件汇总

| 条件 | 累计回报均值 | 样本标准差 | 达到 -170 | 曲线面积均值 | 最后 500 | 轮末成功 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

## 逐 seed

| 条件 | seed | 累计回报 | 达到 -170 | 曲线面积 | 最后 500 | 轮末固定起点 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(seed_lines)}

## 结论

LLM 数据在 **{positive}/5** 个 seed 上的累计回报高于 random 数据。
判断强弱时同时使用最终成功率、达到 -170 的时间和曲线面积；不能只挑
单个有利 seed。若均值与方向不一致，应报告随机初始化异质性。

## 文件

- `per_seed.csv`：五 seed 的全部指标。
- `condition_summary.csv`：均值、标准差和成功数。
- `paired_differences.csv`：逐 seed LLM-random 差值。
- `curves.csv`：全部 GPU 曲线。
- `gpu_llm_vs_random_5seed.png`：逐 seed 回报和平均学习曲线。
- `summary.json`：机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"LLM better seeds: {positive}/5")
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
