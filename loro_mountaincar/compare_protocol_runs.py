"""Compare matched author and legacy evaluation runs on one frozen weight."""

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
from dataset_utils import load_mdp_dataset
from experiment_state import atomic_csv, atomic_json
from train import episode_returns


ROOT = Path(__file__).resolve().parent
DEFAULT_AUTHOR = ROOT / "results/device_control/online_cuda_seed42069"
DEFAULT_LEGACY = ROOT / "results/protocol_cross/cuda42069_legacy"
DEFAULT_OUT = ROOT / "results/comparisons/evaluator_cross_42069"
E1_RUNNER_SNAPSHOT = (
    ROOT / "baselines/gpu_pretrain_v1/reproduce_long_horizon.py"
)
BLOCKS = 5990
PREFIX = 290


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(directory: Path, expected_protocol: str):
    progress = json.loads(
        (directory / "progress.json").read_text(encoding="utf-8")
    )
    scores = pd.read_csv(directory / "online_scores.csv")
    source = json.loads(
        (directory / "pretrained_source.json").read_text(encoding="utf-8")
    )
    if progress["status"] not in {"paused", "complete"}:
        raise ValueError(f"{expected_protocol}: run is not finished")
    if progress["completed_blocks"] != BLOCKS or len(scores) != BLOCKS:
        raise ValueError(f"{expected_protocol}: expected {BLOCKS} blocks")
    if progress["config"]["protocol"] != expected_protocol:
        raise ValueError(f"{expected_protocol}: protocol mismatch")
    if scores[["round", "block"]].duplicated().any():
        raise ValueError(f"{expected_protocol}: duplicate round/block")
    assert scores["round"].eq(1).all()
    assert scores.block.tolist() == list(range(1, BLOCKS + 1))
    assert scores.reward.between(-200, -1).all()
    model_path = directory / "models/round_01_block_5990.d3"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return progress, scores, source, model_path


def metrics(scores: pd.DataFrame, initial: np.ndarray) -> dict:
    rewards = scores.reward.to_numpy()
    improved = np.flatnonzero(rewards > -200)
    return {
        "online_blocks": len(rewards),
        "full_round_cumulative_return": float(rewards.sum()),
        "first_improved_block": int(improved[0] + 1) if improved.size else None,
        "improved_blocks": int(improved.size),
        "last_100_mean_return": float(rewards[-100:].mean()),
        "figure2_prefix_cumulative_return": float(
            initial.sum() + rewards[:PREFIX].sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-dir", type=Path, default=DEFAULT_AUTHOR)
    parser.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    author = read_run(args.author_dir.resolve(), "author")
    legacy = read_run(args.legacy_dir.resolve(), "legacy")
    author_progress, author_scores, author_source, author_model_path = author
    legacy_progress, legacy_scores, legacy_source, legacy_model_path = legacy

    if author_source["sha256"] != legacy_source["sha256"]:
        raise ValueError("Runs did not use the same pretrained weight")
    if author_progress["config"]["seed"] != legacy_progress["config"]["seed"]:
        raise ValueError("Online seeds differ")
    if author_progress["fingerprint"]["files"] != legacy_progress["fingerprint"]["files"]:
        raise ValueError("Data or source-file fingerprints differ")
    if author_progress["fingerprint"]["versions"] != legacy_progress["fingerprint"]["versions"]:
        raise ValueError("Dependency versions differ")
    if author_progress["fingerprint"]["torch_threads"] != legacy_progress["fingerprint"]["torch_threads"]:
        raise ValueError("Thread counts differ")

    author_config = dict(author_progress["config"])
    legacy_config = dict(legacy_progress["config"])
    author_config.pop("output_dir")
    legacy_config.pop("output_dir")
    author_protocol = author_config.pop("protocol")
    legacy_protocol = legacy_config.pop("protocol")
    if author_config != legacy_config:
        raise ValueError("Configuration differs beyond evaluation protocol")
    assert (author_protocol, legacy_protocol) == ("author", "legacy")

    e1_runner_hash = author_progress["fingerprint"]["runner"]
    snapshot_hash = sha256(E1_RUNNER_SNAPSHOT)
    if e1_runner_hash != snapshot_hash:
        raise ValueError("Preserved E1 runner snapshot does not match its result")

    initial = np.asarray(episode_returns(
        load_mdp_dataset(author_progress["config"]["data_path"])
    )[:10])
    author_metrics = metrics(author_scores, initial)
    legacy_metrics = metrics(legacy_scores, initial)

    author_fixed = fixed_start_results(load_model(author_model_path), "author")
    legacy_fixed = fixed_start_results(load_model(legacy_model_path), "legacy")
    fixed_starts = pd.concat([author_fixed, legacy_fixed], ignore_index=True)
    fixed_summary = fixed_starts.groupby("run", as_index=False).agg(
        fixed_start_trials=("seed", "size"),
        fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"),
        fixed_start_mean_peak=("peak", "mean"),
    )

    reward_delta = (
        legacy_scores.reward.to_numpy()
        - author_scores.reward.to_numpy()
    )
    different = np.flatnonzero(reward_delta)
    difference = {
        "different_blocks": int(different.size),
        "first_different_block": int(different[0] + 1) if different.size else None,
        "max_abs_reward_difference": float(np.max(np.abs(reward_delta))),
        "cumulative_return_legacy_minus_author": float(reward_delta.sum()),
    }

    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {"protocol": "author", **author_metrics},
            {"protocol": "legacy", **legacy_metrics},
        ]
    )
    atomic_csv(out / "protocol_summary.csv", summary)
    atomic_csv(out / "fixed_start_summary.csv", fixed_summary)
    atomic_csv(out / "fixed_starts.csv", fixed_starts)
    atomic_csv(
        out / "online_scores_compared.csv",
        pd.DataFrame(
            {
                "block": author_scores.block,
                "author_reward": author_scores.reward,
                "legacy_reward": legacy_scores.reward,
                "legacy_minus_author": reward_delta,
            }
        ),
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        author_scores.block,
        author_scores.reward.rolling(50, min_periods=1).mean(),
        label="author evaluation",
        color="#176a8f",
        lw=1.1,
    )
    ax.plot(
        legacy_scores.block,
        legacy_scores.reward.rolling(50, min_periods=1).mean(),
        label="legacy evaluation",
        color="#c45b22",
        lw=1.1,
    )
    ax.set(
        xlabel="Online block",
        ylabel="Evaluation return (50-block moving mean)",
        title="Same GPU-42069 weight: author vs legacy evaluator",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "protocol_comparison.png", dpi=160)
    plt.close(fig)

    fixed_indexed = fixed_summary.set_index("run")
    atomic_json(
        out / "summary.json",
        {
            "same_pretrained_model_sha256": author_source["sha256"],
            "same_online_seed": author_progress["config"]["seed"],
            "only_protocol_differs_in_config": True,
            "data_and_versions_match": True,
            "e1_runner_snapshot": {
                "path": str(E1_RUNNER_SNAPSHOT),
                "sha256": snapshot_hash,
            },
            "e2_runner_sha256": legacy_progress["fingerprint"]["runner"],
            "protocol_metrics": summary.to_dict(orient="records"),
            "difference": difference,
            "fixed_start_summary": fixed_summary.to_dict(orient="records"),
        },
    )

    author_final_success = int(
        fixed_indexed.loc["author", "fixed_start_successes"]
    )
    legacy_final_success = int(
        fixed_indexed.loc["legacy", "fixed_start_successes"]
    )
    report = f"""# 同权重 author/legacy 评估协议交叉

更新日期：2026-11-25

## 结论

两组从同一个 GPU seed 42069 权重出发，在线 seed 均为 42069，使用相同的
数据、依赖和 5990 块预算，只切换 `evaluate_online` 的评估协议。

完整轮累计回报为 author `{author_metrics['full_round_cumulative_return']:.1f}`、
legacy `{legacy_metrics['full_round_cumulative_return']:.1f}`，legacy 减
author 为 `{difference['cumulative_return_legacy_minus_author']:.1f}`。
两组共有 {difference['different_blocks']} / 5990 个在线点不同，首次不同在
第 {difference['first_different_block']} 块，单点最大回报差为
`{difference['max_abs_reward_difference']:.1f}`。

轮末固定起点成功数为 author **{author_final_success}/64**、legacy
**{legacy_final_success}/64**。

## 主指标

| 指标 | author | legacy |
|---|---:|---:|
| 完整 5990 块累计回报 | {author_metrics['full_round_cumulative_return']:.1f} | {legacy_metrics['full_round_cumulative_return']:.1f} |
| 首次改善块 | {author_metrics['first_improved_block']} | {legacy_metrics['first_improved_block']} |
| 改善块数 | {author_metrics['improved_blocks']} | {legacy_metrics['improved_blocks']} |
| 最后 100 块均值 | {author_metrics['last_100_mean_return']:.2f} | {legacy_metrics['last_100_mean_return']:.2f} |
| Figure 2 前缀 | {author_metrics['figure2_prefix_cumulative_return']:.1f} | {legacy_metrics['figure2_prefix_cumulative_return']:.1f} |
| 轮末固定起点成功 | {author_final_success}/64 | {legacy_final_success}/64 |

## 匹配与代码谱系

- 预训练权重 SHA-256：`{author_source['sha256']}`。
- author 和 legacy 的在线 seed、数据、源码文件及依赖指纹相同。
- E1 运行代码的哈希与
  `baselines/gpu_pretrain_v1/reproduce_long_horizon.py` 完全一致。
- E2 使用当前入口新增的 `--protocol legacy` 和 `--blocks 5990`；默认 blocks
  仍为 5990，训练循环中的唯一行为变量是评估协议。
- 两轮短程恢复测试已证明连续运行与分轮恢复的曲线、模型、优化器和 RNG
  状态完全相同。

## 解释边界

评估器不是只读取分数的旁路：`EnvironmentEvaluator` 会消耗 NumPy 随机数，
因此切换协议会改变后续在线训练轨迹。本实验证明的是“同一权重下评估实现
会改变学习路径”，不是权重差异或设备差异。

论文忠实实验继续使用 author 协议；legacy 仅用于解释历史差异和消融。
前 290 点可能仍无法区分长期能力，最终判断同时使用完整轮和轮末固定起点。

## 文件

- `protocol_summary.csv`：两组主指标。
- `online_scores_compared.csv`：逐块配对回报。
- `fixed_start_summary.csv`：轮末固定起点汇总。
- `fixed_starts.csv`：64 个起点的逐局结果。
- `protocol_comparison.png`：两组 50 块滑动平均曲线。
- `summary.json`：配置、权重、代码谱系和差值的机器可读记录。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(fixed_summary.to_string(index=False))
    print(json.dumps(difference, indent=2, ensure_ascii=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
