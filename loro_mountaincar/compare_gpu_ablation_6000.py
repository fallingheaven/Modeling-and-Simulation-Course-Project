"""Compare the Protocol v2.0 GPU-only 6000-point ablation screen."""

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
BASE = ROOT / "results/gpu_ablation_6000"
DEFAULT_OUT = ROOT / "results/comparisons/gpu_ablation_6000_seed42069"
ONLINE_BLOCKS = 5990
RUNS = {
    "LLM pretrain": ("llm_pretrain__seed42069", "loro", "llm"),
    "Random pretrain": (
        "random_pretrain__seed42069", "random-pretrain", "random-pretrain"
    ),
    "On-policy pretrain": (
        "onpolicy_pretrain__seed42069", "on-policy-pretrain",
        "on-policy-pretrain",
    ),
    "On-policy baseline": (
        "onpolicy__seed42069", "on-policy", None
    ),
    "LORO-mix": ("loro_mix__seed42069", "loro-mix", None),
}
PAIRS = [
    ("LLM pretrain", "LORO-mix"),
    ("LLM pretrain", "On-policy baseline"),
    ("Random pretrain", "On-policy baseline"),
    ("On-policy pretrain", "On-policy baseline"),
]


def read_run(label, directory, method, prefix, expected_seed=42069):
    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    curves = pd.read_csv(directory / "curve_points.csv")
    config = metadata["config"]
    if metadata["status"] != "complete" or metadata["completed_runs"] != 1:
        raise ValueError(f"{label}: expected one complete run")
    if config["method"] != method or config["seed"] != expected_seed:
        raise ValueError(f"{label}: method or seed mismatch")
    if metadata["fingerprint"].get("resolved_device") != "cuda:0":
        raise ValueError(f"{label}: not a GPU result")
    if curves.duplicated(["phase", "run", "episode"]).any():
        raise ValueError(f"{label}: duplicate points within a phase")
    if not curves.reward.between(-200, -1).all():
        raise ValueError(f"{label}: reward range")
    if prefix:
        expected = [prefix] * 10 + ["online"] * (len(curves) - 10)
    else:
        expected = ["online"] * len(curves)
    if curves.phase.tolist() != expected:
        raise ValueError(f"{label}: phase convention mismatch")
    online = curves[curves.phase == "online"].sort_values("episode").head(
        ONLINE_BLOCKS
    )
    if len(online) != ONLINE_BLOCKS:
        raise ValueError(f"{label}: insufficient online blocks")
    model_path = directory / "models/round_01.d3"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return metadata, curves, online, model_path


def metrics(online, model_path):
    rewards = online.reward.to_numpy()
    rolling_10 = pd.Series(rewards).rolling(10, min_periods=10).mean()
    rolling_50 = pd.Series(rewards).rolling(50, min_periods=50).mean()

    def crossing(values, threshold):
        indices = np.flatnonzero(values >= threshold)
        return int(indices[0] + 1) if indices.size else ONLINE_BLOCKS

    model = load_pretrained_ddqn(model_path, "cuda:0")
    fixed = fixed_start_results(model, "policy")
    return {
        "online_blocks": len(rewards),
        "online_cumulative_return": float(rewards.sum()),
        "first_improved_online_block": (
            int(np.flatnonzero(rewards > -200)[0] + 1)
            if np.any(rewards > -200) else None
        ),
        "improved_online_blocks": int((rewards > -200).sum()),
        "first_10avg_ge_-190": crossing(rolling_10.to_numpy(), -190),
        "first_10avg_ge_-170": crossing(rolling_10.to_numpy(), -170),
        "first_50avg_ge_-150": crossing(rolling_50.to_numpy(), -150),
        "learning_curve_area": float(np.maximum(rewards + 200, 0).sum()),
        "last_100_mean": float(rewards[-100:].mean()),
        "last_500_mean": float(rewards[-500:].mean()),
        "fixed_start_successes": int(fixed.success.sum()),
        "fixed_start_trials": len(fixed),
        "target_update_interval": model.config.target_update_interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    summaries, curves_by_condition = [], {}
    for label, (name, method, prefix) in RUNS.items():
        directory = BASE / name
        _, curves, online, model_path = read_run(
            label, directory, method, prefix
        )
        summaries.append({"condition": label, **metrics(online, model_path)})
        curves_by_condition[label] = curves

    summary = pd.DataFrame(summaries)
    summary["order"] = summary.condition.map(
        {label: index for index, label in enumerate(RUNS)}
    )
    summary = summary.sort_values("order").drop(columns="order").reset_index(
        drop=True
    )
    indexed = summary.set_index("condition")
    paired_rows = []
    for candidate, control in PAIRS:
        left, right = indexed.loc[candidate], indexed.loc[control]
        paired_rows.append(
            {
                "candidate": candidate,
                "control": control,
                "cumulative_difference": (
                    left.online_cumulative_return
                    - right.online_cumulative_return
                ),
                "area_difference": (
                    left.learning_curve_area - right.learning_curve_area
                ),
                "time_to_-170_difference": (
                    left["first_10avg_ge_-170"]
                    - right["first_10avg_ge_-170"]
                ),
                "fixed_start_success_difference": (
                    left.fixed_start_successes
                    - right.fixed_start_successes
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", paired)
    atomic_csv(
        out / "all_curves.csv",
        pd.concat(
            [frame.assign(condition=label) for label, frame in curves_by_condition.items()],
            ignore_index=True,
        ),
    )
    atomic_json(
        out / "summary.json",
        {
            "protocol": "v2.0 GPU-only",
            "resolved_device": "cuda:0",
            "seed": 42069,
            "conditions": summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
        },
    )

    colors = {
        "LLM pretrain": "#176a8f",
        "Random pretrain": "#c45b22",
        "On-policy pretrain": "#2c8c88",
        "On-policy baseline": "#7d7d7d",
        "LORO-mix": "#6b5aa6",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, curves in curves_by_condition.items():
        online = curves[curves.phase == "online"].head(ONLINE_BLOCKS)
        axes[0].plot(
            np.arange(1, len(online) + 1),
            online.reward.rolling(50, min_periods=1).mean(),
            label=label,
            color=colors[label],
        )
        row = indexed.loc[label]
        axes[1].scatter(
            row.learning_curve_area,
            row["first_10avg_ge_-170"],
            label=label,
            color=colors[label],
            s=55,
        )
    axes[0].set(
        xlabel="Online block",
        ylabel="Reward (50-block moving mean)",
        title="GPU 6000-point ablation",
    )
    axes[1].set(
        xlabel="Learning-curve area",
        ylabel="Time to 10-block mean -170",
        title="Sample efficiency (censored at 5990)",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gpu_ablation_comparison.png", dpi=160)
    plt.close(fig)

    condition_lines = []
    for _, row in summary.iterrows():
        first = (
            "未改善" if pd.isna(row["first_improved_online_block"])
            else str(int(row["first_improved_online_block"]))
        )
        t170 = (
            "未达到" if row["first_10avg_ge_-170"] == ONLINE_BLOCKS
            else str(int(row["first_10avg_ge_-170"]))
        )
        condition_lines.append(
            f"| {row['condition']} | {row['online_cumulative_return']:.1f} | "
            f"{first} | {t170} | {row['learning_curve_area']:.0f} | "
            f"{row['last_500_mean']:.2f} | "
            f"{int(row['fixed_start_successes'])}/64 | "
            f"{int(row['target_update_interval'])} |"
        )
    paired_lines = []
    for _, row in paired.iterrows():
        paired_lines.append(
            f"| {row['candidate']} - {row['control']} | "
            f"{row['cumulative_difference']:.1f} | "
            f"{row['area_difference']:.0f} | "
            f"{row['time_to_-170_difference']:.0f} | "
            f"{row['fixed_start_success_difference']} |"
        )
    report = f"""# Protocol v2.0 GPU-only 6000 点消融

更新日期：2026-12-02

## 条件

五组均使用 seed 42069；DDQN 预训练、在线更新和主策略推理使用
`cuda:0`。Gym 环境模拟由 CPU 执行。每组保留 5990 个在线块用于比较。

| 条件 | 在线累计回报 | 首次改善 | 达到 -170 | 曲线面积 | 最后 500 | 轮末固定起点 | target |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(condition_lines)}

## 配对比较

| 比较 | 累计回报差 | 曲线面积差 | 达到 -170 时间差 | 固定起点成功差 |
|---|---:|---:|---:|---:|
{chr(10).join(paired_lines)}

差值均为“候选减对照”。时间为正表示候选更慢，负表示候选更快。

## 解释

这是 GPU-only 首轮筛选，只有 seed 42069。最终晋级必须补充 seed
42070–42073，并分开报告成功率和样本效率。CPU 历史结果不参与本表。

## 文件

- `condition_summary.csv`：五组主指标。
- `paired_comparisons.csv`：核心配对差值。
- `all_curves.csv`：全部 GPU 曲线。
- `gpu_ablation_comparison.png`：学习曲线和样本效率。
- `summary.json`：机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
