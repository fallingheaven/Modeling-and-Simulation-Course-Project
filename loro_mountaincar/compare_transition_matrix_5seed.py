"""Compare the fully controlled 2 x 2 transition matrix over five seeds."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_gpu_ablation_6000 import ONLINE_BLOCKS, metrics, read_run
from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
SEEDS = (42069, 42070, 42071, 42072, 42073)
SEED42069_BASE = ROOT / "results/gpu_transition_ablation_6000_controlled_seed"
MATRIX_BASE = ROOT / "results/gpu_transition_ablation_controlled_5seed"
DEFAULT_OUT = ROOT / "results/comparisons/transition_matrix_5seed"
CONDITIONS = {
    "LLM-standard": ("llm-standard", "llm", "standard"),
    "LLM-author-shift": ("llm-author-shift", "llm", "author_shift"),
    "Random-standard": ("random-standard", "random-pretrain", "standard"),
    "Random-author-shift": (
        "random-author-shift",
        "random-pretrain",
        "author_shift",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--update",
        action="store_true",
        help="Regenerate an already-created comparison directory",
    )
    return parser.parse_args()


def run_directory(seed: int, method: str) -> Path:
    base = SEED42069_BASE if seed == 42069 else MATRIX_BASE
    return base / f"{method.replace('-', '_')}__seed{seed}"


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.update:
        raise FileExistsError(f"Nonempty output directory: {out}")

    rows = []
    curves = []
    metadata_rows = []
    for label, (method, prefix, transition_format) in CONDITIONS.items():
        for seed in SEEDS:
            directory = run_directory(seed, method)
            metadata, curve_frame, online, model_path = read_run(
                f"{label} {seed}", directory, method, prefix,
                expected_seed=seed,
            )
            fingerprint = metadata["fingerprint"]
            if fingerprint.get("transition_format") != transition_format:
                raise ValueError(f"{label} {seed}: transition format mismatch")
            if not fingerprint.get(
                "pretrain_seed_reset_after_data_construction"
            ):
                raise ValueError(f"{label} {seed}: uncontrolled pretraining RNG")
            rows.append(
                {
                    "condition": label,
                    "seed": seed,
                    "transition_format": transition_format,
                    **metrics(online, model_path),
                }
            )
            curves.append(
                online.assign(
                    condition=label,
                    seed=seed,
                    block=np.arange(1, ONLINE_BLOCKS + 1),
                )
            )
            metadata_rows.append(
                {
                    "condition": label,
                    "seed": seed,
                    "resolved_device": fingerprint.get("resolved_device"),
                    "transition_corpus_sha256": fingerprint.get(
                        "transition_corpus_sha256"
                    ),
                    "llm_data_seed": fingerprint.get("llm_data_seed"),
                    "model_sha256": metadata.get("model_sha256"),
                }
            )

    per_seed = pd.DataFrame(rows)
    curve_data = pd.concat(curves, ignore_index=True)
    grouped = per_seed.groupby("condition", sort=False)
    summary = grouped.agg(
        seeds=("seed", "nunique"),
        cumulative_return_mean=("online_cumulative_return", "mean"),
        cumulative_return_sample_std=("online_cumulative_return", "std"),
        learning_area_mean=("learning_curve_area", "mean"),
        learning_area_sample_std=("learning_curve_area", "std"),
        last_500_mean=("last_500_mean", "mean"),
        fixed_start_successes=("fixed_start_successes", "sum"),
        fixed_start_trials=("fixed_start_trials", "sum"),
        **{
            "time_to_-170_mean": ("first_10avg_ge_-170", "mean"),
            "time_to_-170_sample_std": ("first_10avg_ge_-170", "std"),
        },
    ).reset_index()
    summary["reached_-170"] = grouped.apply(
        lambda group: int(
            (group["first_10avg_ge_-170"] < ONLINE_BLOCKS).sum()
        ),
        include_groups=False,
    ).to_numpy()
    summary["condition_order"] = summary.condition.map(
        {label: index for index, label in enumerate(CONDITIONS)}
    )
    summary = summary.sort_values("condition_order").drop(
        columns="condition_order"
    ).reset_index(drop=True)

    indexed = per_seed.set_index(["condition", "seed"])
    paired_rows = []
    for seed in SEEDS:
        llm_standard = indexed.loc[("LLM-standard", seed)]
        llm_author = indexed.loc[("LLM-author-shift", seed)]
        random_standard = indexed.loc[("Random-standard", seed)]
        random_author = indexed.loc[("Random-author-shift", seed)]
        paired_rows.append(
            {
                "seed": seed,
                "llm_standard_minus_author_return": (
                    llm_standard.online_cumulative_return
                    - llm_author.online_cumulative_return
                ),
                "random_standard_minus_author_return": (
                    random_standard.online_cumulative_return
                    - random_author.online_cumulative_return
                ),
                "llm_minus_random_standard_return": (
                    llm_standard.online_cumulative_return
                    - random_standard.online_cumulative_return
                ),
                "llm_minus_random_author_return": (
                    llm_author.online_cumulative_return
                    - random_author.online_cumulative_return
                ),
                "llm_standard_minus_author_area": (
                    llm_standard.learning_curve_area
                    - llm_author.learning_curve_area
                ),
                "random_standard_minus_author_area": (
                    random_standard.learning_curve_area
                    - random_author.learning_curve_area
                ),
                "llm_minus_random_standard_area": (
                    llm_standard.learning_curve_area
                    - random_standard.learning_curve_area
                ),
                "llm_minus_random_author_area": (
                    llm_author.learning_curve_area
                    - random_author.learning_curve_area
                ),
                "llm_standard_minus_author_time_to_-170": (
                    llm_standard["first_10avg_ge_-170"]
                    - llm_author["first_10avg_ge_-170"]
                ),
                "random_standard_minus_author_time_to_-170": (
                    random_standard["first_10avg_ge_-170"]
                    - random_author["first_10avg_ge_-170"]
                ),
                "llm_minus_random_standard_time_to_-170": (
                    llm_standard["first_10avg_ge_-170"]
                    - random_standard["first_10avg_ge_-170"]
                ),
                "llm_minus_random_author_time_to_-170": (
                    llm_author["first_10avg_ge_-170"]
                    - random_author["first_10avg_ge_-170"]
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    direction_counts = {
        "LLM_standard_better_than_random": int(
            (paired.llm_minus_random_standard_return > 0).sum()
        ),
        "LLM_author_better_than_random": int(
            (paired.llm_minus_random_author_return > 0).sum()
        ),
        "standard_better_than_author_for_LLM": int(
            (paired.llm_standard_minus_author_return > 0).sum()
        ),
        "standard_better_than_author_for_random": int(
            (paired.random_standard_minus_author_return > 0).sum()
        ),
    }
    robust = (
        direction_counts["LLM_standard_better_than_random"] >= 4
        and direction_counts["LLM_author_better_than_random"] >= 4
    )
    author_better_within_family = (
        5 - direction_counts["standard_better_than_author_for_LLM"]
        + 5 - direction_counts["standard_better_than_author_for_random"]
    )

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "per_seed.csv", per_seed)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", paired)
    atomic_csv(out / "all_curves.csv", curve_data)
    atomic_json(
        out / "summary.json",
        {
            "protocol": "v2.1 controlled RNG, GPU-only",
            "seeds": list(SEEDS),
            "conditions": summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
            "direction_counts": direction_counts,
            "robust_llm_over_random": robust,
            "author_shift_better_within_family_count": (
                author_better_within_family
            ),
            "semantic_canonical_format": "standard",
            "paper_reproduction_format": "author_shift",
            "source_metadata": metadata_rows,
        },
    )

    colors = {
        "LLM-standard": "#176a8f",
        "LLM-author-shift": "#6baed6",
        "Random-standard": "#c45b22",
        "Random-author-shift": "#ef9b61",
    }
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for label in CONDITIONS:
        selected = per_seed[per_seed.condition == label]
        axes[0].plot(
            selected.seed.astype(str),
            selected.online_cumulative_return,
            marker="o",
            label=label,
            color=colors[label],
        )
        axes[1].plot(
            selected.seed.astype(str),
            selected.learning_curve_area,
            marker="o",
            label=label,
            color=colors[label],
        )
        selected_curves = curve_data[curve_data.condition == label]
        mean_curve = (
            selected_curves.groupby("block")
            .reward.mean()
            .rolling(50, min_periods=1)
            .mean()
        )
        axes[2].plot(
            mean_curve.index,
            mean_curve,
            label=label,
            color=colors[label],
        )
    axes[0].set(xlabel="Seed", ylabel="Cumulative return", title="Per-seed return")
    axes[1].set(xlabel="Seed", ylabel="Learning-curve area", title="Per-seed area")
    axes[2].set(
        xlabel="Online block",
        ylabel="Reward (50-block mean across seeds)",
        title="Mean learning curves",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "transition_matrix_5seed.png", dpi=160)
    plt.close(fig)

    summary_lines = []
    for _, row in summary.iterrows():
        summary_lines.append(
            f"| {row.condition} | {row.cumulative_return_mean:.1f} | "
            f"{row.cumulative_return_sample_std:.1f} | "
            f"{int(row['reached_-170'])}/5 | "
            f"{row.learning_area_mean:.0f} | "
            f"{row['time_to_-170_mean']:.0f} | "
            f"{int(row.fixed_start_successes)}/"
            f"{int(row.fixed_start_trials)} |"
        )
    seed_lines = []
    for _, row in per_seed.iterrows():
        seed_lines.append(
            f"| {row.condition} | {int(row.seed)} | "
            f"{row.online_cumulative_return:.1f} | "
            f"{int(row['first_10avg_ge_-170'])} | "
            f"{row.learning_curve_area:.0f} | "
            f"{int(row.fixed_start_successes)}/64 |"
        )
    report = f"""# 完整受控 transition 矩阵：五 seed

更新日期：2026-12-06

这是完整的 2 × 2 × 5 因子实验：

- 数据族：LLM / random；
- transition：standard / author-shift；
- 独立 seed：42069–42073。

所有条件使用 3000 个离线更新、5990 个在线块和 `cuda:0`。每个 seed 的
两种 transition 来自同一 transition 底稿。所有组在数据构造后统一重置
预训练 RNG，并在预训练后统一重置在线 RNG。LLM 数据回放固定使用数据采集
seed 42069；42070–42073 是该扩展实验的独立模型/在线 seed。

## 条件汇总

| 条件 | 累计回报均值 | 样本标准差 | 达到 -170 | 曲线面积均值 | 达到 -170 均值 | 固定起点成功 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

## 逐 seed

| 条件 | seed | 累计回报 | 达到 -170 | 曲线面积 | 固定起点 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(seed_lines)}

## 方向一致性

- LLM-standard 累计回报优于 Random-standard：**{direction_counts['LLM_standard_better_than_random']}/5**。
- LLM-author-shift 累计回报优于 Random-author-shift：**{direction_counts['LLM_author_better_than_random']}/5**。
- standard 优于 author-shift（LLM）：**{direction_counts['standard_better_than_author_for_LLM']}/5**。
- standard 优于 author-shift（Random）：**{direction_counts['standard_better_than_author_for_random']}/5**。

## 判断

{'LLM 相对 random 的优势在两种 transition 格式下均达到至少 4/5 方向一致。' if robust else 'LLM 相对 random 的优势没有同时在两种格式下达到 4/5 方向一致，必须报告 seed 异质性。'}

standard 在 LLM 中胜过 author-shift 的 seed 数为
**{direction_counts['standard_better_than_author_for_LLM']}/5**，在 random 中为
**{direction_counts['standard_better_than_author_for_random']}/5**。因此
author-shift 在 **{author_better_within_family}/10** 个同数据族配对中表现更好。

`standard` 仍是 d3rlpy 语义上正确的 canonical 格式，但五 seed 数据不支持
“standard 普遍提高学习性能”。论文数值复现必须继续单独保留
`author_shift`，任何新性能结论都应同时报告两种格式，或明确说明选用格式。

五 seed 仍是项目扩展样本，且 random 数据由各自 seed 生成；结论只适用于
这组预注册流程，不外推到所有随机初始化。

## 文件

- `condition_summary.csv`：条件级均值、样本标准差和成功数。
- `per_seed.csv`：20 个条件的完整主指标。
- `paired_comparisons.csv`：逐 seed 配对差值。
- `all_curves.csv`：全部 5990 点在线曲线。
- `transition_matrix_5seed.png`：逐 seed 回报、面积和平均学习曲线。
- `summary.json`：机器可读结果和方向计数。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(direction_counts)
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
