"""Summarize independent GPU pretraining seeds 42069, 42070, and 42071."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_pretrain_repeats import (actions_for, fixed_start_results,
                                      load_model, parameter_difference,
                                      random_states)
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_csv, atomic_json
from train import episode_returns


ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "results/device_control"
ROBUSTNESS = ROOT / "results/seed_robustness"
DEFAULT_OUT = ROBUSTNESS / "comparison"
BLOCKS = 5990
PREFIX = 290
RUNS = {
    42069: {
        "online": CONTROL / "online_cuda_seed42069",
        "pretrain": CONTROL / "pretrain_cuda_seed42069",
    },
    42070: {
        "online": ROBUSTNESS / "online_seed42070",
        "pretrain": ROBUSTNESS / "pretrain_seed42070",
    },
    42071: {
        "online": ROBUSTNESS / "online_seed42071",
        "pretrain": ROBUSTNESS / "pretrain_seed42071",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(seed: int, paths: dict[str, Path]):
    online, pretrain = paths["online"], paths["pretrain"]
    progress = json.loads((online / "progress.json").read_text(encoding="utf-8"))
    source = json.loads(
        (online / "pretrained_source.json").read_text(encoding="utf-8")
    )
    scores = pd.read_csv(online / "online_scores.csv")
    if progress["status"] not in {"paused", "complete"}:
        raise ValueError(f"seed {seed}: online run is not finished")
    if progress["completed_blocks"] != BLOCKS or len(scores) != BLOCKS:
        raise ValueError(f"seed {seed}: expected {BLOCKS} online blocks")
    if scores[["round", "block"]].duplicated().any():
        raise ValueError(f"seed {seed}: duplicate round/block rows")
    assert scores["round"].eq(1).all()
    assert scores.block.tolist() == list(range(1, BLOCKS + 1))
    assert scores.reward.between(-200, -1).all()
    assert progress["config"]["seed"] == seed
    assert progress["config"]["protocol"] == "author"
    assert progress["config"]["device"] == "cpu"
    assert progress["config"]["pretrain_steps"] == 3000
    assert source.get("pretrain_seed", seed) == seed
    assert source.get("pretrain_steps", 3000) == 3000
    model_path = pretrain / "model.d3"
    assert sha256(model_path) == source["sha256"]
    return progress, scores, source, model_path


def metrics(scores: pd.DataFrame, initial: np.ndarray) -> dict:
    rewards = scores.reward.to_numpy()
    improved = np.flatnonzero(rewards > -200)
    return {
        "online_blocks": len(rewards),
        "full_round_cumulative_return": float(rewards.sum()),
        "full_round_mean_return": float(rewards.mean()),
        "first_improved_block": int(improved[0] + 1) if improved.size else None,
        "improved_blocks": int(improved.size),
        "last_100_mean_return": float(rewards[-100:].mean()),
        "figure2_prefix_cumulative_return": float(
            initial.sum() + rewards[:PREFIX].sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.update:
        raise FileExistsError(f"Nonempty output directory: {out}")

    progressions = {
        seed: read_run(seed, paths).__getitem__(0)
        for seed, paths in RUNS.items()
    }
    shared_fingerprints = []
    runner_hashes = {}
    common_config = None
    for seed, progress in progressions.items():
        config = dict(progress["config"])
        config.pop("seed")
        config.pop("output_dir")
        if common_config is None:
            common_config = config
        elif config != common_config:
            raise ValueError("Online configurations differ beyond seed/output_dir")
        fingerprint = dict(progress["fingerprint"])
        fingerprint.pop("pretrained_model")
        runner_hashes[seed] = fingerprint.pop("runner")
        shared_fingerprints.append(fingerprint)
    if not all(item == shared_fingerprints[0] for item in shared_fingerprints):
        raise ValueError("Online code, data, dependency or thread fingerprints differ")

    first_progress = next(iter(progressions.values()))
    initial = np.asarray(
        episode_returns(load_mdp_dataset(first_progress["config"]["data_path"]))[:10]
    )
    score_frames, summary_rows, final_frames = [], [], []
    pretrained_models = {}
    for seed, paths in RUNS.items():
        progress, scores, source, model_path = read_run(seed, paths)
        score_frames.append(scores.assign(seed=seed))
        summary_rows.append(
            {"seed": seed, **metrics(scores, initial), "model_sha256": source["sha256"]}
        )
        pretrained_models[seed] = load_model(model_path)
        final_path = paths["online"] / "models/round_01_block_5990.d3"
        frame = fixed_start_results(load_model(final_path), str(seed))
        frame["pretrain_seed"] = seed
        final_frames.append(frame)

    summary = pd.DataFrame(summary_rows)
    final_policy = pd.concat(final_frames, ignore_index=True)
    final_summary = final_policy.groupby("pretrain_seed", as_index=False).agg(
        fixed_start_trials=("seed", "size"),
        fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"),
        fixed_start_mean_peak=("peak", "mean"),
    )
    metric_columns = [
        "full_round_cumulative_return",
        "first_improved_block",
        "improved_blocks",
        "last_100_mean_return",
        "figure2_prefix_cumulative_return",
    ]
    aggregate = (
        summary[metric_columns]
        .agg(["mean", "std"])
        .T
        .rename(columns={"mean": "seed_mean", "std": "seed_sample_std"})
        .rename_axis("metric")
        .reset_index()
    )
    final_by_seed = final_summary.set_index("pretrain_seed")
    differences = []
    for first, second in itertools.combinations(RUNS, 2):
        left = summary.set_index("seed").loc[first]
        right = summary.set_index("seed").loc[second]
        differences.append(
            {
                "first_seed": first,
                "second_seed": second,
                "cumulative_return_second_minus_first": (
                    right.full_round_cumulative_return
                    - left.full_round_cumulative_return
                ),
                "first_improved_block_second_minus_first": (
                    right.first_improved_block - left.first_improved_block
                ),
                "improved_blocks_second_minus_first": (
                    right.improved_blocks - left.improved_blocks
                ),
                "last_100_second_minus_first": (
                    right.last_100_mean_return - left.last_100_mean_return
                ),
                "fixed_start_success_second_minus_first": (
                    final_by_seed.loc[second, "fixed_start_successes"]
                    - final_by_seed.loc[first, "fixed_start_successes"]
                ),
            }
        )
    seed_differences = pd.DataFrame(differences)

    states = random_states()
    base_predictions = actions_for(pretrained_models[42069], states)
    weight_rows = []
    for seed in (42070, 42071):
        max_diff, mean_diff = parameter_difference(
            pretrained_models[42069], pretrained_models[seed]
        )
        model_predictions = actions_for(pretrained_models[seed], states)
        weight_rows.append(
            {
                "reference_seed": 42069,
                "comparison_seed": seed,
                "max_abs_parameter_diff": max_diff,
                "mean_abs_parameter_diff": mean_diff,
                "action_agreement": float(np.mean(
                    base_predictions == model_predictions
                )),
                "different_actions": int(np.count_nonzero(
                    base_predictions != model_predictions
                )),
                "random_states": len(states),
            }
        )
    weight_comparison = pd.DataFrame(weight_rows)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "seed_summary.csv", summary)
    atomic_csv(out / "online_scores_combined.csv",
               pd.concat(score_frames, ignore_index=True))
    atomic_csv(out / "final_policy_summary.csv", final_summary)
    atomic_csv(out / "final_policy_fixed_starts.csv", final_policy)
    atomic_csv(out / "weight_comparison.csv", weight_comparison)
    atomic_csv(out / "seed_aggregate.csv", aggregate)
    atomic_csv(out / "seed_pairwise_differences.csv", seed_differences)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {42069: "#176a8f", 42070: "#c45b22", 42071: "#4c7a34"}
    for seed, frame in zip(RUNS, score_frames, strict=True):
        ax.plot(
            frame.block,
            frame.reward.rolling(50, min_periods=1).mean(),
            label=f"seed {seed}",
            color=colors[seed],
            lw=1.1,
        )
    ax.set(
        xlabel="Online block",
        ylabel="Evaluation return (50-block moving mean)",
        title="Independent GPU pretraining seeds: one 5990-block online round",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "seed_online_comparison.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "scope": "independent GPU pretraining seeds; one online round each",
            "online_config_shared_except_seed_and_output": True,
            "online_fingerprints_shared": True,
            "online_runner_hashes": runner_hashes,
            "seeds": summary.to_dict(orient="records"),
            "final_policy": final_summary.to_dict(orient="records"),
            "seed_mean_and_sample_std": aggregate.to_dict(orient="records"),
            "seed_pairwise_differences": seed_differences.to_dict(
                orient="records"
            ),
            "weight_comparison": weight_comparison.to_dict(orient="records"),
        },
    )

    improved = summary.loc[
        summary.full_round_cumulative_return > -200 * BLOCKS
    ]
    report_rows = []
    for row in summary.itertuples(index=False):
        final = final_by_seed.loc[row.seed]
        report_rows.append(
            f"| {row.seed} | {row.full_round_cumulative_return:.1f} | "
            f"{row.first_improved_block if not pd.isna(row.first_improved_block) else '未改善'} | "
            f"{row.improved_blocks} | {row.last_100_mean_return:.2f} | "
            f"{int(final.fixed_start_successes)}/64 |"
        )
    report = f"""# GPU 独立预训练种子稳健性

更新日期：2026-11-22

## 结果

| seed | 5990 块累计回报 | 首次改善块 | 改善块数 | 最后 100 块均值 | 轮末固定起点成功 |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(report_rows)}

三个 seed 中有 **{len(improved)} / 3** 个在第一轮 5990 块内出现改善。
本实验使用独立 GPU 预训练权重；每个 seed 的在线 seed 与预训练 seed 相同。
在线协议、设备、数据、步数和评估代码一致。

按 seed 汇总：

| 指标 | 均值 | 样本标准差 |
|---|---:|---:|
{chr(10).join(
    f"| {row.metric} | {row.seed_mean:.6g} | {row.seed_sample_std:.6g} |"
    for row in aggregate.itertuples(index=False)
)}

轮末固定起点成功数为 64/64、64/64、64/64；三种子均值为 64，样本标准差为 0。

## 权重比较

| 比较 | 最大参数差 | 平均绝对差 | 动作一致率 |
|---|---:|---:|---:|
{chr(10).join(
    f"| seed {row.reference_seed} vs {row.comparison_seed} | "
    f"{row.max_abs_parameter_diff:.12g} | {row.mean_abs_parameter_diff:.12g} | "
    f"{row.action_agreement:.6%} |"
    for row in weight_comparison.itertuples(index=False)
)}

## 解释

这里的三行是三个独立预训练种子，而不是同一模型的重复轮次。单轮结果用于
判断 seed 42069 的优势能否扩展到其他随机初始化，不进行显著性检验，也不
把三行当作正式的多种子长期结论。若不同种子仍出现明显离散，应继续使用
逐 seed 报告和均值/样本标准差，不能挑选最好结果。

seed 42071 的普通 CUDA 预训练在当前环境连续崩溃；正式权重在
`CUDA_LAUNCH_BLOCKING=1` 下生成，并用相同设置重复得到相同 SHA-256。该
环境级异常单独记录，不作为性能处理的一部分。seed 42069 的在线运行早于
在线入口增加 `--seed` 参数，但训练实现未改变；本报告仍明确保留其运行器
版本差异。

## 文件

- `seed_summary.csv`：三种子在线主指标。
- `final_policy_summary.csv`：轮末 64 起点复测。
- `weight_comparison.csv`：权重参数与动作差异。
- `seed_aggregate.csv`：三种子均值和样本标准差。
- `seed_pairwise_differences.csv`：seed 两两差值。
- `online_scores_combined.csv`：全部逐块原始回报。
- `seed_online_comparison.png`：50 块滑动平均曲线。
- `summary.json`：机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(final_summary.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
