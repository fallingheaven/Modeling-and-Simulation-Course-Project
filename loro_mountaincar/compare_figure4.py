"""Validate and compare the five-round, 300-point Figure 4 conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_pretrain_repeats import load_model
from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/comparisons/figure4_seed42069_poststep"
RUNS = {
    "LLM pretrain": (
        ROOT / "results/online_300/llm_pretrain_cpu_seed42069",
        "loro",
    ),
    "Random pretrain": (
        ROOT / "results/online_300/random_pretrain_3000_seed42069",
        "random-pretrain",
    ),
    "On-policy pretrain": (
        ROOT / "results/online_300/onpolicy_pretrain_poststep_3000_seed42069",
        "on-policy-pretrain",
    ),
    "Pure LLM": (
        ROOT / "results/online_300/llm_only_seed42069",
        "llm-only",
    ),
    "Pure random": (
        ROOT / "results/online_300/random_only_seed42069",
        "random-only",
    ),
    "On-policy baseline": (
        ROOT / "results/online_300/on_policy_3000_seed42069",
        "on-policy",
    ),
}
PAIRINGS = [
    ("LLM pretrain", "Random pretrain"),
    ("LLM pretrain", "On-policy pretrain"),
    ("Random pretrain", "Pure random"),
    ("On-policy pretrain", "On-policy baseline"),
]
TRAINED_METHODS = {
    "loro", "random-pretrain", "on-policy-pretrain", "on-policy"
}


def expected_phases(method: str) -> list[str]:
    if method == "loro":
        return ["llm"] * 10 + ["online"] * 290
    if method in {"random-pretrain", "on-policy-pretrain"}:
        prefix = "random-pretrain" if method == "random-pretrain" else method
        return [prefix] * 10 + ["online"] * 290
    if method == "llm-only":
        return ["llm"] * 300
    if method == "random-only":
        return ["random"] * 300
    if method == "on-policy":
        return ["online"] * 300
    raise ValueError(method)


def read_condition(label: str, directory: Path, method: str):
    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    curves = pd.read_csv(directory / "curve_points.csv")
    config = metadata["config"]
    if metadata["status"] != "complete" or metadata["completed_runs"] != 5:
        raise ValueError(f"{label}: expected five complete rounds")
    if config["method"] != method or config["episodes"] != 300:
        raise ValueError(f"{label}: method or episode count mismatch")
    if config["protocol"] != "author" or config["device"] != "cpu":
        raise ValueError(f"{label}: protocol or device mismatch")
    if len(curves) != 1500 or curves.duplicated(["run", "episode"]).any():
        raise ValueError(f"{label}: invalid curve shape or duplicate")
    if not curves.reward.between(-200, -1).all():
        raise ValueError(f"{label}: reward outside MountainCar range")

    phases = expected_phases(method)
    target_intervals = {}
    for run_index, frame in curves.groupby("run", sort=True):
        frame = frame.sort_values("episode")
        if frame.episode.tolist() != list(range(1, 301)):
            raise ValueError(f"{label} run {run_index}: episode numbering")
        if frame.phase.tolist() != phases:
            raise ValueError(f"{label} run {run_index}: phase mismatch")
        if method in TRAINED_METHODS:
            model_path = (
                directory / "models" / f"round_{int(run_index)+1:02d}.d3"
            )
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
            target_intervals[int(run_index)] = (
                load_model(model_path).config.target_update_interval
            )
    seeds = curves.groupby("run").seed.first().tolist()
    if seeds != list(range(42069, 42074)):
        raise ValueError(f"{label}: unexpected seeds {seeds}")
    return metadata, curves, seeds, target_intervals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    conditions = {}
    per_run_rows, curve_frames = [], []
    for label, (directory, method) in RUNS.items():
        metadata, curves, seeds, target_intervals = read_condition(
            label, directory, method
        )
        conditions[label] = {
            "metadata": metadata,
            "curves": curves,
            "seeds": seeds,
            "target_intervals": target_intervals,
        }
        curve_frames.append(curves.assign(condition=label))
        for run_index, frame in curves.groupby("run", sort=True):
            improved = frame[frame.reward > -200]
            per_run_rows.append(
                {
                    "condition": label,
                    "run": int(run_index) + 1,
                    "seed": int(frame.seed.iloc[0]),
                    "cumulative_return": float(frame.reward.sum()),
                    "first_improved_episode": (
                        int(improved.episode.iloc[0]) if len(improved) else None
                    ),
                    "improved_points": len(improved),
                    "final_10_mean": float(frame.reward.tail(10).mean()),
                    "target_update_interval": target_intervals.get(
                        int(run_index)
                    ),
                }
            )
    per_run = pd.DataFrame(per_run_rows)
    summary = per_run.groupby("condition", as_index=False).agg(
        rounds=("run", "count"),
        cumulative_return_mean=("cumulative_return", "mean"),
        cumulative_return_sample_std=("cumulative_return", "std"),
        first_improved_episode=("first_improved_episode", "min"),
        improved_points=("improved_points", "sum"),
        final_10_mean=("final_10_mean", "mean"),
        target_update_interval=("target_update_interval", "first"),
    )
    order = list(RUNS)
    summary["order"] = summary.condition.map(
        {label: index for index, label in enumerate(order)}
    )
    summary = summary.sort_values("order").drop(columns="order").reset_index(
        drop=True
    )

    indexed = per_run.set_index(["condition", "run"])
    paired_rows = []
    for candidate, control in PAIRINGS:
        left = indexed.loc[candidate]
        right = indexed.loc[control]
        differences = left.cumulative_return - right.cumulative_return
        paired_rows.append(
            {
                "candidate": candidate,
                "control": control,
                "candidate_minus_control_mean": float(differences.mean()),
                "positive_rounds": int((differences > 0).sum()),
                "zero_rounds": int((differences == 0).sum()),
                "negative_rounds": int((differences < 0).sum()),
                "screening_pass": bool(
                    differences.mean() > 0 and (differences > 0).sum() >= 3
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    out.mkdir(parents=True, exist_ok=True)
    all_curves = pd.concat(curve_frames, ignore_index=True)
    atomic_csv(out / "all_curves.csv", all_curves)
    atomic_csv(out / "per_run.csv", per_run)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", paired)

    colors = {
        "LLM pretrain": "#176a8f",
        "Random pretrain": "#c45b22",
        "On-policy pretrain": "#2c8c88",
        "Pure LLM": "#6b5aa6",
        "Pure random": "#9a6c2f",
        "On-policy baseline": "#7d7d7d",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in order:
        frame = conditions[label]["curves"]
        curve = frame.groupby("episode").reward.mean().rolling(
            5, min_periods=1
        ).mean()
        axes[0].plot(curve.index, curve, label=label, color=colors[label])
        runs = per_run[per_run.condition == label]
        axes[1].scatter(
            runs.run, runs.cumulative_return, label=label, color=colors[label]
        )
    axes[0].set(
        xlabel="Figure 2 point",
        ylabel="Reward (5-point moving mean)",
        title="Mean curve across five rounds",
    )
    axes[1].set(
        xlabel="Round",
        ylabel="Cumulative return",
        title="Per-round cumulative return",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figure4_comparison.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "status": "complete",
            "seed_scope": "42069-42073",
            "conditions": summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
            "data_quality_controls_use_same_pretraining_device": True,
            "on_policy_pretrain_definition": (
                "Collect 10 episodes with an online DDQN, then offline-pretrain "
                "a fresh DDQN for 3000 steps on those trajectories."
            ),
        },
    )

    summary_lines = []
    for row in summary.itertuples(index=False):
        first = "未改善" if pd.isna(row.first_improved_episode) else str(
            int(row.first_improved_episode)
        )
        target = (
            "—" if pd.isna(row.target_update_interval)
            else str(int(row.target_update_interval))
        )
        summary_lines.append(
            f"| {row.condition} | {row.cumulative_return_mean:.1f} | "
            f"{row.cumulative_return_sample_std:.1f} | {first} | "
            f"{row.improved_points} | {row.final_10_mean:.2f} | {target} |"
        )
    pair_lines = []
    for row in paired.itertuples(index=False):
        pair_lines.append(
            f"| {row.candidate} - {row.control} | "
            f"{row.candidate_minus_control_mean:.1f} | "
            f"{row.positive_rounds}/5 | {row.screening_pass} |"
        )
    report = f"""# Figure 4 五轮 ×300 点结果

更新日期：2026-11-30

## 条件

- 三个预训练条件统一使用 CPU 预训练、seed 42069–42073、3000 个离线更新。
- `LLM pretrain` 使用 Qwen2.5-7B 的前 10 个 LLM episode。
- `Random pretrain` 使用 10 个均匀随机策略 episode。
- `On-policy pretrain` 先用在线 DDQN 采集 10 个 episode，再用这些轨迹离线
  预训练一个新的 DDQN。
- `Pure LLM` 和 `Pure random` 是描述性下界，不训练模型。
- `On-policy baseline` 复用 Figure 3 的纯在线 DDQN，仅作参照。

## 汇总

| 条件 | 累计回报均值 | 样本标准差 | 首次改善点 | 改善点数 | 最后 10 点均值 | target interval |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

## Protocol 筛选比较

| 比较 | 候选减对照 | 正方向轮数 | 通过 3/5 门槛 |
|---|---:|---:|---:|
{chr(10).join(pair_lines)}

“通过”只是 Protocol v1.0 的探索性晋级条件，不是显著性检验。

## 解释边界

三个预训练条件均使用相同设备、预训练更新数和 target interval 200，因此
LLM/Random/On-policy 数据质量比较不再同时改变设备。只有通过 3/5 方向的
比较才进入独立 seed 扩展或长训练；没有通过的比较按协议停止，不挑选单次
最优 seed。

`On-policy pretrain` 的采集规则是本项目对论文“On-policy data”的明确操作化：
先用在线 DDQN 采集 10 个 episode，再从零离线预训练。该定义和结果共同保存，
避免把在线训练本身误写成离线数据。

## 文件

- `all_curves.csv`：六组共 9000 个曲线点。
- `per_run.csv`：30 个运行/轮次的指标。
- `condition_summary.csv`：条件汇总。
- `paired_comparisons.csv`：预注册比较与晋级结果。
- `figure4_comparison.png`：均值曲线和逐轮累计回报。
- `summary.json`：机器可读汇总和操作化定义。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
