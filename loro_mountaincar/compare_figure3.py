"""Validate and compare the five-round, 300-point Figure 3 conditions."""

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
DEFAULT_OUT = ROOT / "results/comparisons/figure3_seed42069"
RUNS = {
    "LORO shared": (
        ROOT / "results/online_300/loro_gpu42069", "loro"
    ),
    "LORO reload": (
        ROOT / "results/online_300/loro_independent_gpu42069", "loro"
    ),
    "LORO-mix": (
        ROOT / "results/online_300/loro_mix_3000_seed42069", "loro-mix"
    ),
    "On-policy": (
        ROOT / "results/online_300/on_policy_3000_seed42069", "on-policy"
    ),
}
PAIRINGS = [
    ("LORO reload", "LORO-mix"),
    ("LORO reload", "On-policy"),
    ("LORO-mix", "On-policy"),
]


def read_condition(label: str, directory: Path, method: str):
    metadata_path = directory / "metadata.json"
    curve_path = directory / "curve_points.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    curves = pd.read_csv(curve_path)
    config = metadata["config"]
    if metadata["status"] != "complete" or metadata["completed_runs"] != 5:
        raise ValueError(f"{label}: expected five complete rounds")
    if config["method"] != method or config["episodes"] != 300:
        raise ValueError(f"{label}: method or episode count mismatch")
    if config["protocol"] != "author" or config["device"] != "cpu":
        raise ValueError(f"{label}: protocol or device mismatch")
    if curves.duplicated(["run", "episode"]).any():
        raise ValueError(f"{label}: duplicate curve points")
    if len(curves) != 1500:
        raise ValueError(f"{label}: expected 1500 curve points")
    if not curves.reward.between(-200, -1).all():
        raise ValueError(f"{label}: reward outside MountainCar range")

    for run_index, frame in curves.groupby("run", sort=True):
        frame = frame.sort_values("episode")
        if frame.episode.tolist() != list(range(1, 301)):
            raise ValueError(f"{label} run {run_index}: episode numbering")
        expected_phase = (
            ["llm"] * 10 + ["online"] * 290
            if method == "loro"
            else ["online"] * 300
        )
        if frame.phase.tolist() != expected_phase:
            raise ValueError(f"{label} run {run_index}: phase mismatch")
        model_path = directory / "models" / f"round_{int(run_index)+1:02d}.d3"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)

    seeds = curves.groupby("run").seed.first().tolist()
    if label == "LORO shared":
        if seeds != [42069] * 5:
            raise ValueError("LORO shared must retain one initial seed")
        if metadata["seed_semantics"].startswith("seed + run index"):
            raise ValueError("LORO shared seed semantics mismatch")
    else:
        if seeds != list(range(42069, 42074)):
            raise ValueError(f"{label}: unexpected seed labels {seeds}")

    model_configs = []
    for run_index in range(5):
        model_path = directory / "models" / f"round_{run_index+1:02d}.d3"
        model_configs.append(
            load_model(model_path).config.target_update_interval
        )
    return metadata, curves, seeds, model_configs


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
                    "target_update_interval": target_intervals[int(run_index)],
                }
            )
    per_run = pd.DataFrame(per_run_rows)
    condition_summary = per_run.groupby("condition", as_index=False).agg(
        starts=("run", lambda values: int(values.min())),
        rounds=("run", "count"),
        cumulative_return_mean=("cumulative_return", "mean"),
        cumulative_return_sample_std=("cumulative_return", "std"),
        first_improved_episode=("first_improved_episode", "min"),
        improved_points=("improved_points", "sum"),
        final_10_mean=("final_10_mean", "mean"),
        target_update_interval=("target_update_interval", "first"),
    )
    order = list(RUNS)
    condition_summary["order"] = condition_summary.condition.map(
        {name: index for index, name in enumerate(order)}
    )
    condition_summary = condition_summary.sort_values("order").drop(
        columns="order"
    ).reset_index(drop=True)

    paired_rows = []
    indexed = per_run.set_index(["condition", "run"])
    for candidate, control in PAIRINGS:
        first = indexed.loc[candidate]
        second = indexed.loc[control]
        differences = first.cumulative_return - second.cumulative_return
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

    shared = per_run[per_run.condition == "LORO shared"].reset_index(drop=True)
    reloaded = per_run[per_run.condition == "LORO reload"].reset_index(drop=True)
    shared_curves = conditions["LORO shared"]["curves"]
    reload_curves = conditions["LORO reload"]["curves"]
    pd.testing.assert_frame_equal(
        shared_curves[shared_curves.run == 0].reset_index(drop=True),
        reload_curves[reload_curves.run == 0].reset_index(drop=True),
    )

    out.mkdir(parents=True, exist_ok=True)
    all_curves = pd.concat(curve_frames, ignore_index=True)
    atomic_csv(out / "all_curves.csv", all_curves)
    atomic_csv(out / "per_run.csv", per_run)
    atomic_csv(out / "condition_summary.csv", condition_summary)
    atomic_csv(out / "paired_comparisons.csv", paired)

    colors = {
        "LORO shared": "#176a8f",
        "LORO reload": "#2c8c88",
        "LORO-mix": "#c45b22",
        "On-policy": "#6b5aa6",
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
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figure3_comparison.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "status": "complete",
            "seed_scope": "42069 base seed; 42069-42073 online seeds",
            "conditions": condition_summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
            "shared_vs_reload_first_round_equal": True,
            "shared_rounds_correlated": True,
            "known_confound": (
                "LORO inherits pretraining target interval 200; "
                "loro-mix and on-policy use 1000"
            ),
        },
    )

    summary_lines = []
    for row in condition_summary.itertuples(index=False):
        first = "未改善" if pd.isna(row.first_improved_episode) else str(
            int(row.first_improved_episode)
        )
        summary_lines.append(
            f"| {row.condition} | {row.cumulative_return_mean:.1f} | "
            f"{row.cumulative_return_sample_std:.1f} | {first} | "
            f"{row.improved_points} | {row.final_10_mean:.2f} | "
            f"{row.target_update_interval} |"
        )
    pair_lines = []
    for row in paired.itertuples(index=False):
        pair_lines.append(
            f"| {row.candidate} - {row.control} | "
            f"{row.candidate_minus_control_mean:.1f} | "
            f"{row.positive_rounds}/5 | {row.screening_pass} |"
        )
    report = f"""# Figure 3 五轮 ×300 点结果

更新日期：2026-11-30

## 条件

- seed 42069 是基础 seed；独立条件使用在线 seed 42069–42073。
- `LORO shared` 只加载一次 GPU 42069 权重，五轮连续修改同一个模型。
- `LORO reload` 每轮重新加载同一 GPU 42069 权重，并使用新的在线 seed。
- `LORO-mix` 不预训练，只把前 10 条 LLM episode 放入在线 buffer。
- `On-policy` 不使用 LLM 数据或预训练。

## 汇总

| 条件 | 累计回报均值 | 样本标准差 | 首次改善点 | 改善点数 | 最后 10 点均值 | target interval |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

`LORO shared` 的五轮是相互关联样本，标准差只作描述，不能当作五种子的抽样误差。
`LORO reload` 虽然每轮重新加载权重，但五个运行共享同一个外部预训练权重，
因此它们不是五个独立预训练 seed。

## Protocol 筛选比较

| 比较 | 候选减对照 | 正方向轮数 | 通过 3/5 门槛 |
|---|---:|---:|---:|
{chr(10).join(pair_lines)}

“通过”只是 Protocol v1.0 的探索性晋级条件，不是显著性检验。

## 解释

本次短训练中，没有任何核心比较同时达到“均值更高且至少 3/5 轮同方向”。
因此 Figure 3 在当前 300 点预算下没有给出预训练必要性的稳健信号：

- `LORO reload` 的平均回报高于 `LORO-mix` 和 `On-policy`；
- 收益集中于 seed 42070、42071 的少数轮次，方向一致性不足；
- `LORO-mix` 五轮全部停留在 -200；
- `On-policy` 只有 seed 42073 出现少量改善；
- shared LORO 五轮全部停留在 -200，不能与独立 seed 条件配对。

此外，LORO 继续使用预训练模型的 target interval 200，而
loro-mix/on-policy 使用在线新建模型的 1000。因此三个方法的差异是“整套方法
配置”的差异，不能全部归因于 LLM 数据或预训练本身。按 Protocol v1.0，本组
不晋级长训练，也不宣称预训练带来稳定收益。

## 文件

- `all_curves.csv`：四组共 6000 个曲线点。
- `per_run.csv`：20 个运行/轮次的指标。
- `condition_summary.csv`：条件汇总。
- `paired_comparisons.csv`：预注册配对比较与晋级结果。
- `figure3_comparison.png`：均值曲线和逐轮累计回报。
- `summary.json`：机器可读汇总和已知混淆因素。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(condition_summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
