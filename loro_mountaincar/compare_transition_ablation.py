"""Compare standard and author-shifted transitions for LLM/random data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_gpu_ablation_6000 import ONLINE_BLOCKS, metrics, read_run
from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/gpu_transition_ablation_6000_controlled_seed"
DEFAULT_OUT = (
    ROOT
    / "results/comparisons/transition_ablation_6000_controlled_seed42069"
)
RUNS = {
    "LLM-standard": (
        "llm_standard__seed42069",
        "llm-standard",
        "llm",
        "llm",
        "standard",
    ),
    "LLM-author-shift": (
        "llm_author_shift__seed42069",
        "llm-author-shift",
        "llm",
        "llm",
        "author_shift",
    ),
    "Random-standard": (
        "random_standard__seed42069",
        "random-standard",
        "random-pretrain",
        "random",
        "standard",
    ),
    "Random-author-shift": (
        "random_author_shift__seed42069",
        "random-author-shift",
        "random-pretrain",
        "random",
        "author_shift",
    ),
}
PAIRS = (
    ("LLM standard effect", "LLM-standard", "LLM-author-shift"),
    ("Random standard effect", "Random-standard", "Random-author-shift"),
    ("LLM-random under standard", "LLM-standard", "Random-standard"),
    (
        "LLM-random under author-shift",
        "LLM-author-shift",
        "Random-author-shift",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _comparison_row(name, candidate, control, indexed):
    left = indexed.loc[candidate]
    right = indexed.loc[control]
    return {
        "comparison": name,
        "candidate": candidate,
        "control": control,
        "cumulative_return_difference": (
            left.online_cumulative_return
            - right.online_cumulative_return
        ),
        "learning_area_difference": (
            left.learning_curve_area - right.learning_curve_area
        ),
        "time_to_-170_difference": (
            left["first_10avg_ge_-170"]
            - right["first_10avg_ge_-170"]
        ),
        "fixed_start_success_difference": (
            left.fixed_start_successes - right.fixed_start_successes
        ),
    }


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def main() -> None:
    args = parse_args()
    base = args.base_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    rows = []
    curve_frames = []
    metadata_by_label = {}
    for label, (
        directory_name,
        method,
        prefix,
        family,
        expected_format,
    ) in RUNS.items():
        directory = base / directory_name
        metadata, curves, online, model_path = read_run(
            label, directory, method, prefix
        )
        fingerprint = metadata["fingerprint"]
        if fingerprint.get("transition_format") != expected_format:
            raise ValueError(
                f"{label}: expected format {expected_format}, "
                f"got {fingerprint.get('transition_format')}"
            )
        if not fingerprint.get(
            "pretrain_seed_reset_after_data_construction"
        ):
            raise ValueError(
                f"{label}: pretraining did not reset its RNG after data build"
            )
        metadata_by_label[label] = {
            "family": family,
            "format": expected_format,
            "transition_corpus_sha256": fingerprint.get(
                "transition_corpus_sha256"
            ),
            "model_sha256": metadata.get("model_sha256"),
            "resolved_device": fingerprint.get("resolved_device"),
        }
        rows.append(
            {
                "condition": label,
                "family": family,
                "transition_format": expected_format,
                **metrics(online, model_path),
            }
        )
        curve_frames.append(
            online.assign(
                condition=label,
                family=family,
                transition_format=expected_format,
                block=np.arange(1, ONLINE_BLOCKS + 1),
            )
        )

    by_family = {}
    for family in ("llm", "random"):
        values = {
            label: value["transition_corpus_sha256"]
            for label, value in metadata_by_label.items()
            if value["family"] == family
        }
        if len(values) != 2 or len(set(values.values())) != 1:
            raise ValueError(
                f"{family}: formats do not use the same transition corpus: "
                f"{values}"
            )
        if None in values.values():
            raise ValueError(f"{family}: missing transition corpus hash")
        by_family[family] = next(iter(values.values()))

    summary = pd.DataFrame(rows)
    indexed = summary.set_index("condition")
    paired = pd.DataFrame(
        [_comparison_row(*pair, indexed) for pair in PAIRS]
    )
    llm_shift = paired.loc[
        paired.comparison == "LLM standard effect"
    ].iloc[0]
    random_shift = paired.loc[
        paired.comparison == "Random standard effect"
    ].iloc[0]
    standard_order = paired.loc[
        paired.comparison == "LLM-random under standard"
    ].iloc[0]
    author_order = paired.loc[
        paired.comparison == "LLM-random under author-shift"
    ].iloc[0]
    ordering_change = {
        "cumulative_return": (
            _sign(standard_order.cumulative_return_difference)
            != _sign(author_order.cumulative_return_difference)
        ),
        "learning_area": (
            _sign(standard_order.learning_area_difference)
            != _sign(author_order.learning_area_difference)
        ),
        "time_to_-170": (
            _sign(standard_order["time_to_-170_difference"])
            != _sign(author_order["time_to_-170_difference"])
        ),
    }
    ordering_change["any_primary_metric"] = any(
        ordering_change[name]
        for name in ("cumulative_return", "learning_area", "time_to_-170")
    )

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", paired)
    atomic_csv(
        out / "all_curves.csv",
        pd.concat(curve_frames, ignore_index=True),
    )
    atomic_json(
        out / "summary.json",
        {
            "protocol": "v2.1 GPU-only",
            "seed": 42069,
            "online_blocks": ONLINE_BLOCKS,
            "transition_corpus_sha256": by_family,
            "source_metadata": metadata_by_label,
            "conditions": summary.to_dict(orient="records"),
            "paired_comparisons": paired.to_dict(orient="records"),
            "ordering_change": ordering_change,
            "decision": (
                "continue_multi_seed_and_freeze_format"
                if ordering_change["any_primary_metric"]
                else "freeze_canonical_format_without_multi_seed"
            ),
        },
    )

    colors = {
        "LLM-standard": "#176a8f",
        "LLM-author-shift": "#6baed6",
        "Random-standard": "#c45b22",
        "Random-author-shift": "#ef9b61",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for frame in curve_frames:
        label = frame.condition.iloc[0]
        axes[0].plot(
            frame.block,
            frame.reward.rolling(50, min_periods=1).mean(),
            label=label,
            color=colors[label],
        )
        row = indexed.loc[label]
        axes[1].scatter(
            row.learning_curve_area,
            row["first_10avg_ge_-170"],
            label=label,
            color=colors[label],
            s=65,
        )
    axes[0].set(
        xlabel="Online block",
        ylabel="Reward (50-block moving mean)",
        title="Transition timing A/B, seed 42069",
    )
    axes[1].set(
        xlabel="Learning-curve area",
        ylabel="First 10-block mean >= -170",
        title="Sample efficiency (censored at 5990)",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "transition_ablation_comparison.png", dpi=160)
    plt.close(fig)

    condition_lines = []
    for _, row in summary.iterrows():
        first = (
            "未改善"
            if pd.isna(row["first_improved_online_block"])
            else str(int(row["first_improved_online_block"]))
        )
        t170 = (
            "未达到"
            if row["first_10avg_ge_-170"] == ONLINE_BLOCKS
            else str(int(row["first_10avg_ge_-170"]))
        )
        condition_lines.append(
            f"| {row.condition} | {row.transition_format} | "
            f"{row.online_cumulative_return:.1f} | {first} | {t170} | "
            f"{row.learning_curve_area:.0f} | {row.last_500_mean:.2f} | "
            f"{int(row.fixed_start_successes)}/"
            f"{int(row.fixed_start_trials)} |"
        )
    paired_lines = []
    for _, row in paired.iterrows():
        paired_lines.append(
            f"| {row.comparison} | "
            f"{row.cumulative_return_difference:.1f} | "
            f"{row.learning_area_difference:.0f} | "
            f"{row['time_to_-170_difference']:.0f} | "
            f"{row.fixed_start_success_difference} |"
        )
    changed_metrics = [
        name for name, changed in ordering_change.items()
        if name != "any_primary_metric" and changed
    ]
    changed_text = (
        "、".join(changed_metrics) if changed_metrics else "无主要指标"
    )
    if ordering_change["any_primary_metric"]:
        decision_text = "继续多 seed 并冻结 standard"
        interpretation = (
            "transition 时序改变了 LLM/random 的排序，需要先扩展独立 seed "
            "确认该效应，再冻结格式。"
        )
    else:
        decision_text = "冻结 standard，暂不扩展五 seed"
        interpretation = (
            "统一预训练随机流后，历史上 random 优于 LLM 的排序没有复现；"
            "因此 transition 的一步错位不能解释原排序。standard 符合 d3rlpy "
            "的动作前状态语义，后续主实验使用 standard。"
        )
    report = f"""# Transition 时序 A/B：seed 42069（统一预训练随机流）

更新日期：2026-12-05

四组使用相同 seed、10 个数据 episode、3000 个离线更新和 5990 个在线块。
每组语料同时生成 `standard` 与 `author_shift`；动作、奖励、终止边界完全
来自同一底稿。DDQN 训练和推理使用 `cuda:0`，Gym 环境在 CPU。

## 语料一致性

| 数据族 | 两格式共享语料 SHA-256 |
|---|---|
| LLM | `{by_family['llm']}` |
| Random | `{by_family['random']}` |

## 条件

| 条件 | 格式 | 累计回报 | 首次改善 | 达到 -170 | 曲线面积 | 最后 500 | 固定起点成功 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(condition_lines)}

## 配对差值

| 比较 | 累计回报差 | 曲线面积差 | 达到 -170 时间差 | 固定起点成功差 |
|---|---:|---:|---:|---:|
{chr(10).join(paired_lines)}

差值均为“候选减对照”。时间为正表示候选更慢，负表示更快。

## 当前判断

切换到 standard 后，LLM 相对 random 的排序发生变化的指标为：
**{changed_text}**。因此本轮预注册判定为
**{decision_text}**。

{interpretation}

这是单 seed 筛选，不能代替跨 seed 统计。最终格式冻结、是否扩展 42070–42073，
必须结合最终成功率、阈值时间、曲线面积和语料审计共同判断。

## 文件

- `condition_summary.csv`：四组主指标。
- `paired_comparisons.csv`：格式效应与数据族排序差值。
- `all_curves.csv`：四组完整在线曲线。
- `transition_ablation_comparison.png`：学习曲线与样本效率。
- `summary.json`：包含语料哈希、源 metadata 和机器决策。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(json.dumps(ordering_change, ensure_ascii=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
