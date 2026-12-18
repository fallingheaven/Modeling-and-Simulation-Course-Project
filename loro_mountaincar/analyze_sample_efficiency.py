"""Analyze time-to-target and learning-curve area for the 6000-point matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
INPUT = (
    ROOT / "results/comparisons/long_budget_6000_seed_matrix/all_curves.csv"
)
DEFAULT_OUT = (
    ROOT / "results/comparisons/long_budget_6000_sample_efficiency"
)
ONLINE_BLOCKS = 5990
CENSOR = ONLINE_BLOCKS


def first_crossing(values: np.ndarray, threshold: float) -> int:
    index = np.flatnonzero(values >= threshold)
    return int(index[0] + 1) if index.size else CENSOR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    source = pd.read_csv(args.input)
    required = {"condition", "seed", "episode", "reward", "phase"}
    if not required.issubset(source.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(source.columns))}")

    rows = []
    for (condition, seed), frame in source.groupby(["condition", "seed"]):
        online = frame[frame.phase == "online"].sort_values("episode")
        if len(online) != ONLINE_BLOCKS:
            raise ValueError(f"{condition} {seed}: expected {ONLINE_BLOCKS} blocks")
        rewards = online.reward.to_numpy(dtype=float)
        rolling_10 = pd.Series(rewards).rolling(10, min_periods=10).mean()
        rolling_50 = pd.Series(rewards).rolling(50, min_periods=50).mean()
        improvement = float(np.maximum(rewards + 200.0, 0.0).sum())
        rows.append(
            {
                "condition": condition,
                "seed": int(seed),
                "first_above_-200": (
                    int(np.flatnonzero(rewards > -200)[0] + 1)
                    if np.any(rewards > -200) else CENSOR
                ),
                "first_10avg_ge_-190": first_crossing(
                    rolling_10.to_numpy(), -190
                ),
                "first_10avg_ge_-170": first_crossing(
                    rolling_10.to_numpy(), -170
                ),
                "first_50avg_ge_-150": first_crossing(
                    rolling_50.to_numpy(), -150
                ),
                "learning_curve_area": improvement,
                "online_mean_return": float(rewards.mean()),
                "last_500_mean_return": float(rewards[-500:].mean()),
            }
        )
    per_seed = pd.DataFrame(rows)

    def summary(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "seeds": int(group.seed.nunique()),
                "reached_-170": int(
                    (group["first_10avg_ge_-170"] < CENSOR).sum()
                ),
                "reached_-150_stable": int(
                    (group["first_50avg_ge_-150"] < CENSOR).sum()
                ),
                "median_censored_time_to_-170": float(
                    group["first_10avg_ge_-170"].median()
                ),
                "median_censored_time_to_-150": float(
                    group["first_50avg_ge_-150"].median()
                ),
                "mean_learning_curve_area": float(
                    group.learning_curve_area.mean()
                ),
                "learning_curve_area_sample_std": float(
                    group.learning_curve_area.std(ddof=1)
                ),
                "last_500_mean": float(group.last_500_mean_return.mean()),
            }
        )

    condition_summary = (
        per_seed.groupby("condition")
        .apply(summary, include_groups=False)
        .reset_index()
    )
    order = ["LLM pretrain", "Random pretrain", "On-policy pretrain"]
    condition_summary["order"] = condition_summary.condition.map(
        {label: index for index, label in enumerate(order)}
    )
    condition_summary = condition_summary.sort_values("order").drop(
        columns="order"
    ).reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "sample_efficiency_by_seed.csv", per_seed)
    atomic_csv(out / "sample_efficiency_summary.csv", condition_summary)

    colors = {
        "LLM pretrain": "#176a8f",
        "Random pretrain": "#c45b22",
        "On-policy pretrain": "#2c8c88",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for condition in order:
        selected = per_seed[per_seed.condition == condition]
        axes[0].scatter(
            selected["first_10avg_ge_-170"],
            selected["first_50avg_ge_-150"],
            label=condition,
            color=colors[condition],
            s=55,
        )
        axes[1].scatter(
            selected.seed.astype(str),
            selected.learning_curve_area,
            label=condition,
            color=colors[condition],
            s=55,
        )
    axes[0].axvline(CENSOR, color="gray", linestyle="--", lw=1)
    axes[0].axhline(CENSOR, color="gray", linestyle="--", lw=1)
    axes[0].set(
        xlabel="First 10-block mean >= -170",
        ylabel="First 50-block mean >= -150",
        title="Time to approach target (censored at 5990)",
    )
    axes[1].set(
        xlabel="Seed",
        ylabel="Learning-curve area",
        title="Area above the -200 floor",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sample_efficiency.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "scope": "post-hoc sample-efficiency analysis; no new training",
            "censor_block": CENSOR,
            "per_seed": per_seed.to_dict(orient="records"),
            "condition_summary": condition_summary.to_dict(orient="records"),
        },
    )

    per_seed_lines = []
    for _, row in per_seed.iterrows():
        def show(value):
            return "未达到" if value == CENSOR else str(int(value))

        per_seed_lines.append(
            f"| {row['condition']} | {int(row['seed'])} | "
            f"{show(row['first_above_-200'])} | "
            f"{show(row['first_10avg_ge_-170'])} | "
            f"{show(row['first_50avg_ge_-150'])} | "
            f"{row['learning_curve_area']:.0f} |"
        )
    summary_lines = []
    for _, row in condition_summary.iterrows():
        summary_lines.append(
            f"| {row['condition']} | {int(row['reached_-170'])}/3 | "
            f"{int(row['reached_-150_stable'])}/3 | "
            f"{row['median_censored_time_to_-170']:.0f} | "
            f"{row['median_censored_time_to_-150']:.0f} | "
            f"{row['mean_learning_curve_area']:.0f} |"
        )
    best_area_row = condition_summary.loc[
        condition_summary.mean_learning_curve_area.idxmax()
    ]
    llm = condition_summary.set_index("condition").loc["LLM pretrain"]
    random = condition_summary.set_index("condition").loc["Random pretrain"]
    on_policy = condition_summary.set_index("condition").loc[
        "On-policy pretrain"
    ]
    report = f"""# 6000 点样本效率分析

更新日期：2026-12-02

本分析不新增训练，只重新解释三种子 ×6000 点矩阵。最终成功率回答“是否
学会”，样本效率回答“多快接近解”。

## 指标

- 首次改善：在线回报第一次高于 -200。
- 接近解：连续 10 个在线块的均值第一次达到 -170。
- 稳定接近：连续 50 个在线块的均值第一次达到 -150。
- 学习曲线面积：`sum(max(reward + 200, 0))`，同时反映学习速度和持续时间。
- 未达到阈值按 5990 块右删失。

## 条件汇总

| 条件 | 达到 -170 | 稳定达到 -150 | 中位删失时间 -170 | 中位删失时间 -150 | 平均曲线面积 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

## 逐 seed

| 条件 | seed | 首次改善 | 10 块均值达到 -170 | 50 块均值达到 -150 | 学习曲线面积 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(per_seed_lines)}

## 判断

LORO 的核心应优先看“接近解所需时间”和“学习曲线面积”。在当前 6000 点
结果中，平均学习曲线面积最高的是 **{best_area_row.condition}**
（{best_area_row.mean_learning_curve_area:.0f}）。三种数据达到 -170 的
seed 数分别为 LLM **{int(llm['reached_-170'])}/3**、Random
**{int(random['reached_-170'])}/3**、On-policy
**{int(on_policy['reached_-170'])}/3**。

因此，评价 LORO 不能只看最终成功率，但也不能只看少数成功轨迹的最快学习
速度。必须同时报告成功比例、阈值时间和学习曲线面积；当前实现仍未给出
LLM 数据在所有随机初始化上一致更快接近解的稳健证据。

## 文件

- `sample_efficiency_by_seed.csv`：逐 seed 时间阈值与面积。
- `sample_efficiency_summary.csv`：条件级样本效率汇总。
- `sample_efficiency.png`：阈值时间散点及逐 seed 曲线面积。
- `summary.json`：机器可读结果。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(per_seed.to_string(index=False))
    print(condition_summary.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
