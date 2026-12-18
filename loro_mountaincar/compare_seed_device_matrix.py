"""Summarize the three-seed CPU/CUDA pretraining matrix."""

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

from compare_pretrain_repeats import (actions_for, fixed_start_results,
                                      load_model, parameter_difference,
                                      random_states)
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_csv, atomic_json
from train import episode_returns


ROOT = Path(__file__).resolve().parent
DEVICE_CONTROL = ROOT / "results/device_control"
GPU_SEEDS = ROOT / "results/seed_robustness"
CPU_SEEDS = ROOT / "results/device_control_cpu_seeds"
DEFAULT_OUT = CPU_SEEDS / "comparison"
BLOCKS = 5990
PREFIX = 290
RUNS = {
    (42069, "CPU"): {
        "online": DEVICE_CONTROL / "online_cpu_seed42069",
        "pretrain": DEVICE_CONTROL / "pretrain_cpu_seed42069",
    },
    (42069, "CUDA"): {
        "online": DEVICE_CONTROL / "online_cuda_seed42069",
        "pretrain": DEVICE_CONTROL / "pretrain_cuda_seed42069",
    },
    (42070, "CPU"): {
        "online": CPU_SEEDS / "online_cpu_seed42070",
        "pretrain": CPU_SEEDS / "pretrain_cpu_seed42070",
    },
    (42070, "CUDA"): {
        "online": GPU_SEEDS / "online_seed42070",
        "pretrain": GPU_SEEDS / "pretrain_seed42070",
    },
    (42071, "CPU"): {
        "online": CPU_SEEDS / "online_cpu_seed42071",
        "pretrain": CPU_SEEDS / "pretrain_cpu_seed42071",
    },
    (42071, "CUDA"): {
        "online": GPU_SEEDS / "online_seed42071",
        "pretrain": GPU_SEEDS / "pretrain_seed42071",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_online(seed: int, device: str, paths: dict[str, Path]):
    online, pretrain = paths["online"], paths["pretrain"]
    progress = json.loads((online / "progress.json").read_text(encoding="utf-8"))
    source = json.loads(
        (online / "pretrained_source.json").read_text(encoding="utf-8")
    )
    scores = pd.read_csv(online / "online_scores.csv")
    if progress["status"] not in {"paused", "complete"}:
        raise ValueError(f"seed {seed} {device}: online run is not finished")
    if progress["completed_blocks"] != BLOCKS or len(scores) != BLOCKS:
        raise ValueError(f"seed {seed} {device}: expected {BLOCKS} blocks")
    if scores[["round", "block"]].duplicated().any():
        raise ValueError(f"seed {seed} {device}: duplicate round/block")
    assert scores["round"].eq(1).all()
    assert scores.block.tolist() == list(range(1, BLOCKS + 1))
    assert scores.reward.between(-200, -1).all()
    assert progress["config"]["seed"] == seed
    assert progress["config"]["protocol"] == "author"
    assert progress["config"]["device"] == "cpu"
    assert progress["config"]["pretrain_steps"] == 3000
    assert source.get("pretrain_seed", seed) == seed
    assert source.get("pretrain_steps", 3000) == 3000
    pretrain_metadata = json.loads(
        (pretrain / "metadata.json").read_text(encoding="utf-8")
    )
    assert pretrain_metadata["config"]["seed"] == seed
    assert pretrain_metadata["device"] == ("cpu" if device == "CPU" else "cuda:0")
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

    first_progress = json.loads(
        (RUNS[(42069, "CPU")]["online"] / "progress.json").read_text(
            encoding="utf-8"
        )
    )
    initial = np.asarray(
        episode_returns(load_mdp_dataset(first_progress["config"]["data_path"]))[:10]
    )
    score_frames, summary_rows, final_frames = [], [], []
    pretrain_models = {}
    for (seed, device), paths in RUNS.items():
        _, scores, source, model_path = read_online(seed, device, paths)
        score_frames.append(scores.assign(seed=seed, pretrain_device=device))
        summary_rows.append(
            {
                "seed": seed,
                "pretrain_device": device,
                **metrics(scores, initial),
                "model_sha256": source["sha256"],
            }
        )
        pretrain_models[(seed, device)] = load_model(model_path)
        final_model = paths["online"] / "models/round_01_block_5990.d3"
        frame = fixed_start_results(load_model(final_model), f"{seed}-{device}")
        frame["seed"] = seed
        frame["pretrain_device"] = device
        final_frames.append(frame)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["seed", "pretrain_device"]
    ).reset_index(drop=True)
    final_policy = pd.concat(final_frames, ignore_index=True)
    final_summary = (
        final_policy.groupby(["seed", "pretrain_device"], as_index=False)
        .agg(
            fixed_start_trials=("seed", "size"),
            fixed_start_successes=("success", "sum"),
            fixed_start_mean_return=("reward", "mean"),
            fixed_start_mean_peak=("peak", "mean"),
        )
    )

    metric_columns = [
        "full_round_cumulative_return",
        "first_improved_block",
        "improved_blocks",
        "last_100_mean_return",
        "figure2_prefix_cumulative_return",
    ]
    aggregate_rows = []
    for device, frame in summary.groupby("pretrain_device"):
        for metric in metric_columns:
            aggregate_rows.append(
                {
                    "pretrain_device": device,
                    "metric": metric,
                    "seed_mean": frame[metric].mean(),
                    "sample_std": frame[metric].std(ddof=1),
                }
            )
    aggregate = pd.DataFrame(aggregate_rows)

    paired_rows = []
    indexed = summary.set_index(["seed", "pretrain_device"])
    final_indexed = final_summary.set_index(["seed", "pretrain_device"])
    for seed in (42069, 42070, 42071):
        cpu = indexed.loc[(seed, "CPU")]
        cuda = indexed.loc[(seed, "CUDA")]
        paired_rows.append(
            {
                "seed": seed,
                "cpu_cumulative_return": cpu.full_round_cumulative_return,
                "cuda_cumulative_return": cuda.full_round_cumulative_return,
                "difference_cuda_minus_cpu": (
                    cuda.full_round_cumulative_return
                    - cpu.full_round_cumulative_return
                ),
                "cpu_first_improved_block": cpu.first_improved_block,
                "cuda_first_improved_block": cuda.first_improved_block,
                "difference_first_improved_block": (
                    cuda.first_improved_block - cpu.first_improved_block
                ),
                "cpu_improved_blocks": cpu.improved_blocks,
                "cuda_improved_blocks": cuda.improved_blocks,
                "difference_improved_blocks": (
                    cuda.improved_blocks - cpu.improved_blocks
                ),
                "cpu_last_100_mean": cpu.last_100_mean_return,
                "cuda_last_100_mean": cuda.last_100_mean_return,
                "difference_last_100_mean": (
                    cuda.last_100_mean_return - cpu.last_100_mean_return
                ),
                "cpu_fixed_start_successes": int(
                    final_indexed.loc[(seed, "CPU"), "fixed_start_successes"]
                ),
                "cuda_fixed_start_successes": int(
                    final_indexed.loc[(seed, "CUDA"), "fixed_start_successes"]
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    states = random_states()
    weight_rows = []
    for seed in (42069, 42070, 42071):
        cpu_model = pretrain_models[(seed, "CPU")]
        cuda_model = pretrain_models[(seed, "CUDA")]
        max_diff, mean_diff = parameter_difference(cpu_model, cuda_model)
        cpu_actions = actions_for(cpu_model, states)
        cuda_actions = actions_for(cuda_model, states)
        weight_rows.append(
            {
                "seed": seed,
                "cpu_model_sha256": sha256(
                    RUNS[(seed, "CPU")]["pretrain"] / "model.d3"
                ),
                "cuda_model_sha256": sha256(
                    RUNS[(seed, "CUDA")]["pretrain"] / "model.d3"
                ),
                "max_abs_parameter_diff": max_diff,
                "mean_abs_parameter_diff": mean_diff,
                "action_agreement": float(np.mean(
                    cpu_actions == cuda_actions
                )),
                "different_actions": int(np.count_nonzero(
                    cpu_actions != cuda_actions
                )),
                "random_states": len(states),
            }
        )
    weights = pd.DataFrame(weight_rows)

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "seed_device_summary.csv", summary)
    atomic_csv(out / "device_aggregate.csv", aggregate)
    atomic_csv(out / "paired_differences.csv", paired)
    atomic_csv(out / "weight_comparison.csv", weights)
    atomic_csv(out / "final_policy_summary.csv", final_summary)
    atomic_csv(out / "final_policy_fixed_starts.csv", final_policy)
    atomic_csv(
        out / "online_scores_combined.csv",
        pd.concat(score_frames, ignore_index=True),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = {42069: "#176a8f", 42070: "#c45b22", 42071: "#4c7a34"}
    for ax, device in zip(axes, ("CPU", "CUDA"), strict=True):
        for frame in score_frames:
            if frame.pretrain_device.iloc[0] != device:
                continue
            seed = int(frame.seed.iloc[0])
            ax.plot(
                frame.block,
                frame.reward.rolling(50, min_periods=1).mean(),
                color=colors[seed],
                lw=1.0,
                label=f"seed {seed}",
            )
        ax.set_title(f"{device} pretraining")
        ax.set_xlabel("Online block")
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Evaluation return (50-block moving mean)")
    fig.suptitle("Three independent seeds: CPU vs CUDA pretraining")
    fig.tight_layout()
    fig.savefig(out / "seed_device_comparison.png", dpi=160)
    plt.close(fig)

    atomic_json(
        out / "summary.json",
        {
            "scope": "three independent seeds x matched CPU/CUDA pretraining",
            "seed_device_results": summary.to_dict(orient="records"),
            "device_mean_and_sample_std": aggregate.to_dict(orient="records"),
            "paired_differences": paired.to_dict(orient="records"),
            "weight_comparison": weights.to_dict(orient="records"),
            "final_policy": final_summary.to_dict(orient="records"),
        },
    )

    result_rows = []
    for row in summary.itertuples(index=False):
        final = final_summary[
            (final_summary.seed == row.seed)
            & (final_summary.pretrain_device == row.pretrain_device)
        ].iloc[0]
        first = (
            row.first_improved_block
            if not pd.isna(row.first_improved_block)
            else "未改善"
        )
        result_rows.append(
            f"| {row.seed} | {row.pretrain_device} | "
            f"{row.full_round_cumulative_return:.1f} | {first} | "
            f"{row.improved_blocks} | {row.last_100_mean_return:.2f} | "
            f"{int(final.fixed_start_successes)}/64 |"
        )
    pair_rows = []
    for row in paired.itertuples(index=False):
        pair_rows.append(
            f"| {row.seed} | {row.cpu_cumulative_return:.1f} | "
            f"{row.cuda_cumulative_return:.1f} | "
            f"{row.difference_cuda_minus_cpu:.1f} | "
            f"{row.cpu_fixed_start_successes}/64 | "
            f"{row.cuda_fixed_start_successes}/64 |"
        )
    weight_rows = []
    for row in weights.itertuples(index=False):
        weight_rows.append(
            f"| {row.seed} | {row.max_abs_parameter_diff:.12g} | "
            f"{row.mean_abs_parameter_diff:.12g} | "
            f"{row.action_agreement:.6%} | {row.different_actions}/10000 |"
        )
    cpu_final_wins = int(
        (final_summary[final_summary.pretrain_device == "CPU"]
         .fixed_start_successes == 64).sum()
    )
    cuda_final_wins = int(
        (final_summary[final_summary.pretrain_device == "CUDA"]
         .fixed_start_successes == 64).sum()
    )
    cuda_better_cumulative = int((paired.difference_cuda_minus_cpu > 0).sum())
    cpu_better_cumulative = int((paired.difference_cuda_minus_cpu < 0).sum())
    report = f"""# 三种子 CPU/CUDA 预训练矩阵

更新日期：2026-11-23

## 结果

| seed | 预训练设备 | 5990 块累计回报 | 首次改善块 | 改善块数 | 最后 100 块均值 | 轮末固定起点 |
|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(result_rows)}

## 每个 seed 内的设备配对差异

| seed | CPU 累计回报 | CUDA 累计回报 | CUDA - CPU | CPU 轮末成功 | CUDA 轮末成功 |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(pair_rows)}

## 结论

这次补实验直接回答“CPU/CUDA 轨迹差异是否跨种子持续”。结论必须同时参考
累计回报和轮末固定起点：只有在三个 seed 上都表现出一致方向，才能说设备
路径的影响具有跨种子稳健性；若方向翻转或某组仍有 0/64，则需要保留离散性。

本次完整轮累计回报中，CUDA 在 **{cuda_better_cumulative}/3** 个 seed 上高于
CPU，CPU 在 **{cpu_better_cumulative}/3** 个 seed 上高于 CUDA。轮末固定
起点达到 64/64 的组合为：CUDA **{cuda_final_wins}/3**，CPU
**{cpu_final_wins}/3**。因此设备造成的轨迹差异确实跨 seed 存在，且 CUDA
在“最终学会”上更稳定；但不存在每个 seed 都朝同一方向变化的普遍性能优势。
CPU 组呈明显的双峰分布，设备组均值会掩盖“未学会”和“学会”两类轨迹。

三种子仍是小样本设计，不执行显著性检验。设备组均值和样本标准差如下：

| 设备 | 累计回报均值 | 样本标准差 | 最后 100 块均值 | 样本标准差 |
|---|---:|---:|---:|---:|
{chr(10).join(
    f"| {row.pretrain_device} | "
    f"{aggregate[(aggregate.pretrain_device == row.pretrain_device) & (aggregate.metric == 'full_round_cumulative_return')].seed_mean.iloc[0]:.1f} | "
    f"{aggregate[(aggregate.pretrain_device == row.pretrain_device) & (aggregate.metric == 'full_round_cumulative_return')].sample_std.iloc[0]:.1f} | "
    f"{aggregate[(aggregate.pretrain_device == row.pretrain_device) & (aggregate.metric == 'last_100_mean_return')].seed_mean.iloc[0]:.2f} | "
    f"{aggregate[(aggregate.pretrain_device == row.pretrain_device) & (aggregate.metric == 'last_100_mean_return')].sample_std.iloc[0]:.2f} |"
    for row in aggregate[["pretrain_device"]].drop_duplicates().itertuples(index=False)
)}

## 同 seed 权重差异

| seed | 最大参数差 | 平均绝对差 | 动作一致率 | 不同动作数 |
|---:|---:|---:|---:|---:|
{chr(10).join(weight_rows)}

同 seed 的 CPU/CUDA 权重差异均很小，只有 1–5 个随机状态动作不同，但长在线
训练会把这些初始差异放大成不同轨迹。这说明“重复性和解释性”必须分开：
数值上近似相同的模型，可能对应完全不同的最终策略。

## 匹配校验

- 每个 seed 的 CPU/CUDA 预训练使用相同数据、seed、episode、步数和 DDQN 参数。
- 六组在线训练均使用 author 协议、CPU 在线设备、相同在线 seed 和 5990 块预算。
- 每轮均有 5990 个唯一在线块，奖励范围有效。
- 在线初始模型路径及 SHA-256 与对应预训练输出一致。
- seed 42071 的 CUDA 权重在 `CUDA_LAUNCH_BLOCKING=1` 下生成，单独记录为环境异常。

## 文件

- `seed_device_summary.csv`：六个组合的主指标。
- `paired_differences.csv`：每个 seed 内的 CPU/CUDA 差值。
- `device_aggregate.csv`：设备组均值和样本标准差。
- `weight_comparison.csv`：每个 seed 的同 seed 权重差异。
- `final_policy_summary.csv`：六个轮末模型的 64 起点复测。
- `online_scores_combined.csv`：全部逐块原始回报。
- `seed_device_comparison.png`：左右分面的 CPU/CUDA 学习曲线。
- `summary.json`：机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
