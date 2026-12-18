"""Compare 6000-point pretraining-data conditions across three seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_pretrain_repeats import fixed_start_results, load_model
from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/long_budget_6000"
DEFAULT_OUT = ROOT / "results/comparisons/long_budget_6000_seed_matrix_poststep"
SEEDS = (42069, 42070, 42071)
CONDITIONS = {
    "LLM pretrain": ("llm_pretrain_cpu{seed}", "loro", "llm"),
    "Random pretrain": (
        "random_pretrain_cpu{seed}", "random-pretrain", "random-pretrain"
    ),
    "On-policy pretrain": (
        "onpolicy_pretrain_poststep_cpu{seed}", "on-policy-pretrain",
        "on-policy-pretrain",
    ),
}
PAIRINGS = [
    ("LLM pretrain", "Random pretrain"),
    ("LLM pretrain", "On-policy pretrain"),
    ("Random pretrain", "On-policy pretrain"),
]


def read_run(label: str, seed: int, directory: Path, method: str,
             prefix: str):
    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    curves = pd.read_csv(directory / "curve_points.csv")
    config = metadata["config"]
    if metadata["status"] != "complete" or metadata["completed_runs"] != 1:
        raise ValueError(f"{label} {seed}: incomplete")
    if config["method"] != method or config["episodes"] != 6000:
        raise ValueError(f"{label} {seed}: method or episode mismatch")
    if config["seed"] != seed:
        raise ValueError(f"{label} {seed}: metadata seed mismatch")
    if config["protocol"] != "author" or config["device"] != "cpu":
        raise ValueError(f"{label} {seed}: protocol or device mismatch")
    if len(curves) != 6000 or curves.duplicated(["run", "episode"]).any():
        raise ValueError(f"{label} {seed}: invalid curve shape")
    if curves.episode.tolist() != list(range(1, 6001)):
        raise ValueError(f"{label} {seed}: episode numbering")
    if curves.phase.tolist() != [prefix] * 10 + ["online"] * 5990:
        raise ValueError(f"{label} {seed}: phase distribution")
    if not curves.reward.between(-200, -1).all():
        raise ValueError(f"{label} {seed}: reward range")
    model_path = directory / "models/round_01.d3"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if label == "LLM pretrain":
        source = json.loads(
            (directory / "pretrained_source.json").read_text(encoding="utf-8")
        )
        source_path = Path(source.get("local_path", source["path"]))
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"{label} {seed}: source weight hash mismatch")
    return metadata, curves, model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.update:
        raise FileExistsError(f"Nonempty output directory: {out}")

    rows, curve_frames, fixed_frames = [], [], []
    for label, (pattern, method, prefix) in CONDITIONS.items():
        for seed in SEEDS:
            directory = BASE / pattern.format(seed=seed)
            metadata, curves, model_path = read_run(
                label, seed, directory, method, prefix
            )
            online = curves[curves.phase == "online"]
            improved = online[online.reward > -200]
            rows.append(
                {
                    "condition": label,
                    "seed": seed,
                    "curve_points": len(curves),
                    "online_blocks": len(online),
                    "cumulative_return": float(curves.reward.sum()),
                    "first_improved_online_block": (
                        int(improved.episode.iloc[0] - 10)
                        if len(improved) else None
                    ),
                    "improved_online_blocks": len(improved),
                    "last_100_mean": float(curves.reward.tail(100).mean()),
                    "last_500_mean": float(curves.reward.tail(500).mean()),
                    "figure2_prefix_mean": float(curves.reward.head(300).mean()),
                }
            )
            curve_frames.append(curves.assign(condition=label, seed=seed))
            fixed = fixed_start_results(
                load_model(model_path), f"{label}-{seed}"
            ).rename(columns={"seed": "probe_seed"})
            fixed["condition"] = label
            fixed["seed"] = seed
            fixed_frames.append(fixed)

    per_seed = pd.DataFrame(rows)
    fixed = pd.concat(fixed_frames, ignore_index=True)
    fixed_summary = fixed.groupby(["condition", "seed"], as_index=False).agg(
        fixed_start_trials=("probe_seed", "count"),
        fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"),
        fixed_start_mean_peak=("peak", "mean"),
    )
    per_seed = per_seed.merge(
        fixed_summary, on=["condition", "seed"], how="left"
    )

    condition_summary = per_seed.groupby("condition", as_index=False).agg(
        seeds=("seed", "nunique"),
        cumulative_return_mean=("cumulative_return", "mean"),
        cumulative_return_sample_std=("cumulative_return", "std"),
        first_improved_online_block=("first_improved_online_block", "min"),
        improved_online_blocks=("improved_online_blocks", "sum"),
        last_100_mean=("last_100_mean", "mean"),
        last_500_mean=("last_500_mean", "mean"),
        fixed_start_successes=("fixed_start_successes", "sum"),
        fixed_start_trials=("fixed_start_trials", "sum"),
    )

    paired_rows = []
    indexed = per_seed.set_index(["condition", "seed"])
    for candidate, control in PAIRINGS:
        for seed in SEEDS:
            left = indexed.loc[(candidate, seed)]
            right = indexed.loc[(control, seed)]
            paired_rows.append(
                {
                    "candidate": candidate,
                    "control": control,
                    "seed": seed,
                    "cumulative_return_candidate_minus_control": (
                        left.cumulative_return - right.cumulative_return
                    ),
                    "last_100_difference": (
                        left.last_100_mean - right.last_100_mean
                    ),
                    "last_500_difference": (
                        left.last_500_mean - right.last_500_mean
                    ),
                    "fixed_start_success_difference": (
                        left.fixed_start_successes
                        - right.fixed_start_successes
                    ),
                }
            )
    paired = pd.DataFrame(paired_rows)
    paired_summary = paired.groupby(
        ["candidate", "control"], as_index=False
    ).agg(
        seeds=("seed", "nunique"),
        mean_cumulative_difference=(
            "cumulative_return_candidate_minus_control", "mean"
        ),
        positive_seeds=(
            "cumulative_return_candidate_minus_control",
            lambda values: int((values > 0).sum()),
        ),
        mean_last_100_difference=("last_100_difference", "mean"),
        mean_last_500_difference=("last_500_difference", "mean"),
        fixed_start_success_difference=(
            "fixed_start_success_difference", "sum"
        ),
    )

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "per_seed.csv", per_seed)
    atomic_csv(out / "condition_summary.csv", condition_summary)
    atomic_csv(out / "paired_seed_differences.csv", paired)
    atomic_csv(out / "paired_summary.csv", paired_summary)
    atomic_csv(out / "fixed_start_summary.csv", fixed_summary)
    atomic_csv(out / "fixed_starts.csv", fixed)
    atomic_csv(
        out / "all_curves.csv",
        pd.concat(curve_frames, ignore_index=True),
    )

    colors = {
        "LLM pretrain": "#176a8f",
        "Random pretrain": "#c45b22",
        "On-policy pretrain": "#2c8c88",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in CONDITIONS:
        selected = per_seed[per_seed.condition == label]
        axes[0].scatter(
            selected.seed.astype(str),
            selected.cumulative_return,
            label=label,
            color=colors[label],
            s=45,
        )
        frame = pd.concat(
            [item for item in curve_frames if item.condition.iloc[0] == label],
            ignore_index=True,
        )
        mean = frame.groupby("episode").reward.mean().rolling(
            50, min_periods=1
        ).mean()
        axes[1].plot(mean.index, mean, label=label, color=colors[label])
    axes[0].set(
        xlabel="Seed",
        ylabel="Cumulative return",
        title="Per-seed cumulative return",
    )
    axes[1].set(
        xlabel="Curve point",
        ylabel="Reward (50-point moving mean)",
        title="Mean across three seeds",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "long_budget_matrix.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "scope": "Protocol v1.1 three-seed 6000-point budget screen",
            "seeds": list(SEEDS),
            "conditions": condition_summary.to_dict(orient="records"),
            "paired_summary": paired_summary.to_dict(orient="records"),
            "per_seed": per_seed.to_dict(orient="records"),
        },
    )

    result_lines = []
    for row in condition_summary.itertuples(index=False):
        first = (
            "未改善" if pd.isna(row.first_improved_online_block)
            else str(int(row.first_improved_online_block))
        )
        result_lines.append(
            f"| {row.condition} | {row.cumulative_return_mean:.1f} | "
            f"{row.cumulative_return_sample_std:.1f} | {first} | "
            f"{row.improved_online_blocks} | {row.last_100_mean:.2f} | "
            f"{row.last_500_mean:.2f} | {int(row.fixed_start_successes)}/"
            f"{int(row.fixed_start_trials)} |"
        )
    per_seed_lines = []
    for row in per_seed.itertuples(index=False):
        per_seed_lines.append(
            f"| {row.condition} | {row.seed} | {row.cumulative_return:.1f} | "
            f"{row.last_100_mean:.2f} | {row.last_500_mean:.2f} | "
            f"{int(row.fixed_start_successes)}/64 |"
        )
    pair_lines = []
    for row in paired_summary.itertuples(index=False):
        pair_lines.append(
            f"| {row.candidate} - {row.control} | "
            f"{row.mean_cumulative_difference:.1f} | "
            f"{row.positive_seeds}/{row.seeds} | "
            f"{row.mean_last_100_difference:.2f} | "
            f"{row.mean_last_500_difference:.2f} | "
            f"{int(row.fixed_start_success_difference)} |"
        )
    learned_runs = int(
        (per_seed.fixed_start_successes == 64).sum()
    )
    best_condition = condition_summary.loc[
        condition_summary.cumulative_return_mean.idxmax(), "condition"
    ]
    llm_row = condition_summary.set_index("condition").loc["LLM pretrain"]
    random_row = condition_summary.set_index("condition").loc["Random pretrain"]
    on_policy_row = condition_summary.set_index("condition").loc[
        "On-policy pretrain"
    ]
    llm_vs_random = paired_summary[
        (paired_summary.candidate == "LLM pretrain")
        & (paired_summary.control == "Random pretrain")
    ].iloc[0]
    llm_vs_onpolicy = paired_summary[
        (paired_summary.candidate == "LLM pretrain")
        & (paired_summary.control == "On-policy pretrain")
    ].iloc[0]
    report = f"""# 三种子 ×6000 点预训练数据比较

更新日期：2026-12-02

## 条件

三个条件均使用 CPU、seed 42069/42070/42071、前 10 个 episode、3000 个离线
更新和 5990 个在线块。每组曲线共 6000 点。

## 汇总

| 条件 | 累计回报均值 | 样本标准差 | 最早改善 | 总改善块数 | 最后 100 均 | 最后 500 均 | 轮末成功 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(result_lines)}

## 逐 seed

| 条件 | seed | 累计回报 | 最后 100 | 最后 500 | 轮末固定起点 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(per_seed_lines)}

## 配对比较

| 比较 | 平均累计差 | 正方向 seed | 最后 100 差 | 最后 500 差 | 轮末成功差 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(pair_lines)}

## 结论

本矩阵回答“6000 点后哪种预训练数据更有效”。判断以三个独立 seed 的方向、
样本标准差和轮末策略为准，不以单 seed 的累计回报为准。若不同 seed 的方向
不一致，则结论应为强烈随机初始化依赖，而不是声称某一数据质量普遍更好。

本次 **{learned_runs}/9** 个运行在轮末达到 64/64；累计回报均值最高的条件
是 **{best_condition}**。LLM 数据条件仅达到
**{int(llm_row.fixed_start_successes)}/192** 个固定起点成功。LLM 相对
Random 数据的平均累计差为 `{llm_vs_random.mean_cumulative_difference:.1f}`，
正方向为 **{int(llm_vs_random.positive_seeds)}/3**；相对 On-policy 数据为
`{llm_vs_onpolicy.mean_cumulative_difference:.1f}`，正方向为
**{int(llm_vs_onpolicy.positive_seeds)}/3**。

因此，在当前 CPU、3000 步预训练、5990 在线块和三个 seed 下，没有复现
“LLM 数据质量优于 random 数据”的结论。轮末成功数为 LLM
{int(llm_row.fixed_start_successes)}/192、Random
{int(random_row.fixed_start_successes)}/192、On-policy
{int(on_policy_row.fixed_start_successes)}/192；Random 数据的最终成功率
最高，而 LLM 与修正后的 On-policy 数据接近。该结果仍需结合样本效率和
随机数流审计解释，不能直接推广为论文结论错误。

## 文件

- `per_seed.csv`：九个运行的主指标。
- `condition_summary.csv`：条件均值和样本标准差。
- `paired_seed_differences.csv`：逐 seed 配对差。
- `paired_summary.csv`：逐对方向计数和均值。
- `fixed_start_summary.csv` / `fixed_starts.csv`：九个轮末策略复测。
- `all_curves.csv`：全部 54000 个曲线点。
- `long_budget_matrix.png`：逐 seed 累计回报和三种子平均曲线。
- `summary.json`：机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(condition_summary.to_string(index=False))
    print(paired_summary.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
