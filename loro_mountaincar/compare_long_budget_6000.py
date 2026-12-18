"""Compare the first 6000-point budget screen for pretraining data quality."""

from __future__ import annotations

import argparse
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
DEFAULT_OUT = ROOT / "results/comparisons/long_budget_6000_seed42069"
RUNS = {
    "LLM pretrain": (
        ROOT / "results/long_budget_6000/llm_pretrain_cpu42069",
        "loro",
        "llm",
    ),
    "Random pretrain": (
        ROOT / "results/long_budget_6000/random_pretrain_cpu42069",
        "random-pretrain",
        "random-pretrain",
    ),
    "On-policy pretrain": (
        ROOT / "results/long_budget_6000/onpolicy_pretrain_cpu42069",
        "on-policy-pretrain",
        "on-policy-pretrain",
    ),
}


def read_condition(label: str, directory: Path, method: str, prefix: str):
    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    curves = pd.read_csv(directory / "curve_points.csv")
    config = metadata["config"]
    if metadata["status"] != "complete" or metadata["completed_runs"] != 1:
        raise ValueError(f"{label}: expected one complete run")
    if config["method"] != method or config["episodes"] != 6000:
        raise ValueError(f"{label}: method or episode mismatch")
    if config["protocol"] != "author" or config["device"] != "cpu":
        raise ValueError(f"{label}: protocol or device mismatch")
    if len(curves) != 6000 or curves.duplicated(["run", "episode"]).any():
        raise ValueError(f"{label}: invalid curve shape")
    if curves.episode.tolist() != list(range(1, 6001)):
        raise ValueError(f"{label}: episode numbering mismatch")
    expected = [prefix] * 10 + ["online"] * 5990
    if curves.phase.tolist() != expected:
        raise ValueError(f"{label}: phase mismatch")
    if not curves.reward.between(-200, -1).all():
        raise ValueError(f"{label}: reward outside MountainCar range")
    model_path = directory / "models/round_01.d3"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return metadata, curves, model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    summaries, curves_by_condition, fixed_frames = [], {}, []
    figure2_points = []
    for label, (directory, method, prefix) in RUNS.items():
        _, curves, model_path = read_condition(
            label, directory, method, prefix
        )
        curves_by_condition[label] = curves
        online = curves[curves.phase == "online"]
        improved = online[online.reward > -200]
        metrics = {
            "condition": label,
            "curve_points": len(curves),
            "online_blocks": len(online),
            "cumulative_return": float(curves.reward.sum()),
            "online_cumulative_return": float(online.reward.sum()),
            "first_improved_online_block": (
                int(improved.episode.iloc[0] - 10) if len(improved) else None
            ),
            "improved_online_blocks": len(improved),
            "last_100_mean": float(curves.reward.tail(100).mean()),
            "last_500_mean": float(curves.reward.tail(500).mean()),
            "figure2_prefix_mean": float(curves.reward.head(300).mean()),
        }
        summaries.append(metrics)
        figure2_points.append(
            curves.head(300).assign(condition=label)
        )
        fixed = fixed_start_results(load_model(model_path), label)
        fixed_frames.append(fixed)

    summary = pd.DataFrame(summaries)
    fixed_starts = pd.concat(fixed_frames, ignore_index=True)
    fixed_summary = fixed_starts.groupby("run", as_index=False).agg(
        fixed_start_trials=("seed", "size"),
        fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"),
        fixed_start_mean_peak=("peak", "mean"),
    )
    summary = summary.merge(
        fixed_summary.rename(columns={"run": "condition"}),
        on="condition",
        how="left",
    )

    paired_rows = []
    baseline = summary.set_index("condition").loc["LLM pretrain"]
    for condition in ("Random pretrain", "On-policy pretrain"):
        candidate = summary.set_index("condition").loc[condition]
        paired_rows.append(
            {
                "comparison": f"LLM pretrain - {condition}",
                "cumulative_return_difference": (
                    baseline.cumulative_return - candidate.cumulative_return
                ),
                "last_100_difference": (
                    baseline.last_100_mean - candidate.last_100_mean
                ),
                "last_500_difference": (
                    baseline.last_500_mean - candidate.last_500_mean
                ),
                "fixed_start_success_difference": (
                    baseline.fixed_start_successes
                    - candidate.fixed_start_successes
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", paired)
    atomic_csv(
        out / "all_curves.csv",
        pd.concat(curves_by_condition.values(), ignore_index=True).assign(
            condition=np.repeat(
                list(curves_by_condition), [len(frame) for frame in curves_by_condition.values()]
            )
        ),
    )
    atomic_csv(
        out / "figure2_points.csv",
        pd.concat(figure2_points, ignore_index=True),
    )
    atomic_csv(out / "fixed_start_summary.csv", fixed_summary)
    atomic_csv(out / "fixed_starts.csv", fixed_starts)

    colors = {
        "LLM pretrain": "#176a8f",
        "Random pretrain": "#c45b22",
        "On-policy pretrain": "#2c8c88",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, curves in curves_by_condition.items():
        axes[0].plot(
            curves.episode,
            curves.reward.rolling(50, min_periods=1).mean(),
            label=label,
            color=colors[label],
        )
        axes[1].plot(
            curves.episode.head(300),
            curves.reward.head(300),
            label=label,
            color=colors[label],
            alpha=0.75,
        )
    axes[0].set(
        xlabel="Curve point",
        ylabel="Reward (50-point moving mean)",
        title="6000-point training budget",
    )
    axes[1].set(
        xlabel="Figure 2 point",
        ylabel="Episode reward",
        title="First 300 points",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "long_budget_comparison.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "scope": "Protocol v1.1 exploratory 6000-point budget screen",
            "seed": 42069,
            "conditions": summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
            "multi_seed_confirmation": False,
        },
    )

    result_lines = []
    for row in summary.itertuples(index=False):
        first = (
            "未改善" if pd.isna(row.first_improved_online_block)
            else str(int(row.first_improved_online_block))
        )
        result_lines.append(
            f"| {row.condition} | {row.cumulative_return:.1f} | {first} | "
            f"{row.improved_online_blocks} | {row.last_100_mean:.2f} | "
            f"{row.last_500_mean:.2f} | {int(row.fixed_start_successes)}/64 |"
        )
    pair_lines = []
    for row in paired.itertuples(index=False):
        pair_lines.append(
            f"| {row.comparison} | {row.cumulative_return_difference:.1f} | "
            f"{row.last_100_difference:.2f} | "
            f"{row.last_500_difference:.2f} | "
            f"{int(row.fixed_start_success_difference)} |"
        )
    report = f"""# 6000 点长预算首轮比较

更新日期：2026-12-01

## 设计

三组均使用 seed 42069、CPU 预训练、前 10 个 episode 和 3000 个离线更新，
随后执行 5990 个在线块（每条曲线共 6000 点）。本组是一个 seed 的探索性
预算筛选，不是完整统计确认。

## 结果

| 条件 | 累计回报 | 首次在线改善 | 改善块数 | 最后 100 块 | 最后 500 块 | 轮末固定起点 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(result_lines)}

## 配对差值

| 比较 | 累计回报差 | 最后 100 块差 | 最后 500 块差 | 轮末成功差 |
|---|---:|---:|---:|---:|
{chr(10).join(pair_lines)}

## 解释边界

本实验直接回答“300 点是否太短”。只有长预算中差异持续且轮末策略仍在，
才有必要增加 seed 42070、42071。单 seed 结果不能用于显著性结论。

## 文件

- `condition_summary.csv`：三组全部主指标。
- `paired_comparisons.csv`：LLM 与两个数据对照的差值。
- `all_curves.csv`：全部 18000 个曲线点。
- `figure2_points.csv`：每组前 300 点。
- `fixed_start_summary.csv` / `fixed_starts.csv`：轮末策略复测。
- `long_budget_comparison.png`：长曲线与前 300 点图。
- `summary.json`：机器可读结果。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
