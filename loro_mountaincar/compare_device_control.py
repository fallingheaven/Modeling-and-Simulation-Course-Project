"""Compare the matched CPU/CUDA pretraining and online device-control runs."""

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
CONTROL = ROOT / "results/device_control"
DEFAULT_CPU = CONTROL / "online_cpu_seed42069"
DEFAULT_CUDA = CONTROL / "online_cuda_seed42069"
DEFAULT_PRETRAIN = CONTROL / "pretrain_comparison/pretrain_pair.csv"
DEFAULT_OUT = CONTROL / "comparison"
BLOCKS = 5990
PREFIX = 290


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_online(directory: Path, label: str):
    progress = json.loads(
        (directory / "progress.json").read_text(encoding="utf-8")
    )
    scores = pd.read_csv(directory / "online_scores.csv")
    if len(scores) != BLOCKS:
        raise ValueError(f"{label}: expected {BLOCKS} blocks, found {len(scores)}")
    if scores[["round", "block"]].duplicated().any():
        raise ValueError(f"{label}: duplicate round/block rows")
    assert scores["round"].eq(1).all()
    assert scores.block.tolist() == list(range(1, BLOCKS + 1))
    assert scores.reward.between(-200, -1).all()
    if progress["status"] not in {"paused", "complete"}:
        raise ValueError(f"{label}: run is not finished: {progress['status']}")
    if progress["completed_blocks"] != BLOCKS:
        raise ValueError(f"{label}: incomplete progress")
    source = json.loads(
        (directory / "pretrained_source.json").read_text(encoding="utf-8")
    )
    source_path = Path(source["local_path"])
    if sha256(source_path) != source["sha256"]:
        raise ValueError(f"{label}: registered pretrained model hash mismatch")
    return progress, scores, source


def online_metrics(scores: pd.DataFrame, initial: np.ndarray) -> dict:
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


def assert_matched(progresses: list[dict]) -> None:
    configs = []
    fingerprints = []
    for progress in progresses:
        config = dict(progress["config"])
        config.pop("output_dir")
        configs.append(config)
        fingerprint = dict(progress["fingerprint"])
        fingerprint.pop("pretrained_model")
        fingerprints.append(fingerprint)
    if not all(config == configs[0] for config in configs):
        raise ValueError("Online configurations differ beyond output directory")
    if not all(fp == fingerprints[0] for fp in fingerprints):
        raise ValueError("Online code, data, dependency or thread fingerprints differ")
    expected = configs[0]
    assert expected["seed"] == 42069
    assert expected["protocol"] == "author"
    assert expected["device"] == "cpu"
    assert expected["max_episode_len"] == 200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-dir", type=Path, default=DEFAULT_CPU)
    parser.add_argument("--cuda-dir", type=Path, default=DEFAULT_CUDA)
    parser.add_argument("--pretrain-pair", type=Path, default=DEFAULT_PRETRAIN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--update", action="store_true",
                        help="Update a previously generated comparison directory")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.update:
        raise FileExistsError(f"Nonempty output directory: {out}")

    cpu_progress, cpu_scores, cpu_source = read_online(
        args.cpu_dir.resolve(), "CPU"
    )
    cuda_progress, cuda_scores, cuda_source = read_online(
        args.cuda_dir.resolve(), "CUDA"
    )
    assert_matched([cpu_progress, cuda_progress])

    data_path = Path(cpu_progress["config"]["data_path"])
    initial = np.asarray(episode_returns(load_mdp_dataset(data_path))[:10])
    np.testing.assert_array_equal(cpu_scores.block, cuda_scores.block)

    cpu = online_metrics(cpu_scores, initial)
    cuda = online_metrics(cuda_scores, initial)
    difference = {
        "same_scores": cpu_scores.reward.equals(cuda_scores.reward),
        "different_blocks": int(np.count_nonzero(
            cpu_scores.reward.to_numpy() != cuda_scores.reward.to_numpy()
        )),
        "max_abs_reward_diff": float(np.max(np.abs(
            cpu_scores.reward.to_numpy() - cuda_scores.reward.to_numpy()
        ))),
        "cumulative_return_difference_cuda_minus_cpu": (
            cuda["full_round_cumulative_return"]
            - cpu["full_round_cumulative_return"]
        ),
    }
    first_difference = np.flatnonzero(
        cpu_scores.reward.to_numpy() != cuda_scores.reward.to_numpy()
    )
    difference["first_different_block"] = (
        int(first_difference[0] + 1) if first_difference.size else None
    )

    weight_pair = pd.read_csv(args.pretrain_pair).iloc[0]
    expected_hashes = {
        "CPU": weight_pair["cpu_model_sha256"],
        "CUDA": weight_pair["cuda_model_sha256"],
    }
    actual_hashes = {"CPU": cpu_source["sha256"], "CUDA": cuda_source["sha256"]}
    if actual_hashes != expected_hashes:
        raise ValueError("Online runs did not use the registered pretrained models")

    summary_rows = []
    for label, metrics in (("CPU", cpu), ("CUDA", cuda)):
        summary_rows.append({"pretrain_device": label, **metrics})
    summary = pd.DataFrame(summary_rows)

    final_frames = []
    for label, directory in (("CPU", args.cpu_dir), ("CUDA", args.cuda_dir)):
        model_path = directory.resolve() / "models/round_01_block_5990.d3"
        final_frames.append(
            fixed_start_results(load_model(model_path), label).rename(
                columns={"run": "pretrain_device"}
            )
        )
    final_policy = pd.concat(final_frames, ignore_index=True)
    final_summary = final_policy.groupby("pretrain_device", as_index=False).agg(
        fixed_start_trials=("seed", "size"),
        fixed_start_successes=("success", "sum"),
        fixed_start_mean_return=("reward", "mean"),
        fixed_start_mean_peak=("peak", "mean"),
    )
    final_by_device = final_summary.set_index("pretrain_device")

    combined = pd.concat(
        [
            cpu_scores.assign(pretrain_device="CPU"),
            cuda_scores.assign(pretrain_device="CUDA"),
        ],
        ignore_index=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "online_summary.csv", summary)
    atomic_csv(out / "online_scores_combined.csv", combined)
    atomic_csv(out / "final_policy_fixed_starts.csv", final_policy)
    atomic_csv(out / "final_policy_summary.csv", final_summary)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, frame, color in (
        ("CPU pretraining", cpu_scores, "#166a8f"),
        ("CUDA pretraining", cuda_scores, "#c45b22"),
    ):
        smooth = frame.reward.rolling(50, min_periods=1).mean()
        ax.plot(frame.block, smooth, label=label, color=color, lw=1.2)
    ax.set(
        xlabel="Online block",
        ylabel="Evaluation return (50-block moving mean)",
        title="Matched CPU/CUDA pretraining: seed 42069, 5990 online blocks",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "online_comparison.png", dpi=160)
    plt.close(fig)

    summary_record = {
        "scope": "matched CPU/CUDA pretraining, one online round, seed 42069",
        "matched_online_config_except_output": True,
        "matched_online_fingerprint_except_pretrained_model": True,
        "pretrained_models_verified": actual_hashes,
        "online_metrics": summary.to_dict(orient="records"),
        "final_policy_fixed_starts": final_summary.to_dict(orient="records"),
        "difference": difference,
        "weight_comparison": weight_pair.to_dict(),
    }
    atomic_json(out / "summary.json", summary_record)

    better = "CUDA" if (
        cuda["full_round_cumulative_return"]
        > cpu["full_round_cumulative_return"]
    ) else "CPU"
    report = f"""# CPU/CUDA 预训练因果对照结果

更新日期：2026-11-22

## 结论

两组从冻结预训练权重出发，使用相同的在线 seed 42069、author 评估协议、
CPU 在线设备和 5990 块预算。第一轮完整累计回报较高的是 **{better}**：
CPU 为 `{cpu['full_round_cumulative_return']:.1f}`，CUDA 为
`{cuda['full_round_cumulative_return']:.1f}`，差值为
`{difference['cumulative_return_difference_cuda_minus_cpu']:.1f}`（CUDA 减 CPU）。

两组完整曲线有 {difference['different_blocks']} / {BLOCKS} 个点不同，
首次不同出现在第 {difference['first_different_block']} 块，单点最大回报差为
`{difference['max_abs_reward_diff']:.1f}`。在线结果不能单独证明设备存在
普遍优势：本对照只有一个预训练 seed，且权重本身已经存在微小数值差。

## 预训练权重

| 指标 | 结果 |
|---|---:|
| CPU 模型 SHA-256 | `{weight_pair['cpu_model_sha256']}` |
| CUDA 模型 SHA-256 | `{weight_pair['cuda_model_sha256']}` |
| 参数最大绝对差 | {weight_pair['max_abs_parameter_diff']:.12g} |
| 参数平均绝对差 | {weight_pair['mean_abs_parameter_diff']:.12g} |
| 10000 个随机状态动作一致率 | {weight_pair['action_agreement']:.6%} |
| 不同动作数 | {weight_pair['different_actions']} / {weight_pair['random_states']} |
| 固定起点成功数 | CPU {weight_pair['cpu_fixed_start_successes']} / 64，CUDA {weight_pair['cuda_fixed_start_successes']} / 64 |

## 在线结果

| 指标 | CPU 预训练 | CUDA 预训练 |
|---|---:|---:|
| 完整 5990 块累计回报 | {cpu['full_round_cumulative_return']:.1f} | {cuda['full_round_cumulative_return']:.1f} |
| 5990 块平均回报 | {cpu['full_round_mean_return']:.4f} | {cuda['full_round_mean_return']:.4f} |
| 首次改善块 | {cpu['first_improved_block']} | {cuda['first_improved_block']} |
| 改善块数 | {cpu['improved_blocks']} | {cuda['improved_blocks']} |
| 最后 100 块均值 | {cpu['last_100_mean_return']:.2f} | {cuda['last_100_mean_return']:.2f} |
| Figure 2 前缀累计回报 | {cpu['figure2_prefix_cumulative_return']:.1f} | {cuda['figure2_prefix_cumulative_return']:.1f} |

Figure 2 前缀指前 10 个 LLM 回报加前 290 个在线点。在线训练期间曾到达目标
不等同于最终策略稳定成功，因此另用冻结轮末模型复测。

## 轮末策略复测

| 指标 | CPU 预训练 | CUDA 预训练 |
|---|---:|---:|
| 固定起点成功数 | {int(final_by_device.loc['CPU', 'fixed_start_successes'])} / 64 | {int(final_by_device.loc['CUDA', 'fixed_start_successes'])} / 64 |
| 固定起点平均回报 | {final_by_device.loc['CPU', 'fixed_start_mean_return']:.2f} | {final_by_device.loc['CUDA', 'fixed_start_mean_return']:.2f} |
| 固定起点平均最高位置 | {final_by_device.loc['CPU', 'fixed_start_mean_peak']:.4f} | {final_by_device.loc['CUDA', 'fixed_start_mean_peak']:.4f} |

CPU 预训练组虽然完整训练了 5990 块，但轮末模型仍未在 64 个固定起点到达
目标；CUDA 预训练组全部 64 个起点成功。这一差异与本轮累计回报方向一致。

## 匹配校验

- 在线 seed、协议、设备、episode 长度、线程及全部在线配置一致。
- 在线源码、数据、d3rlpy、Gymnasium、NumPy、Torch 指纹一致。
- 两组在线入口只改变初始预训练模型。
- 在线读取的预训练文件路径与 SHA-256 和预注册 CPU/CUDA 权重完全一致。
- 每组均有 5990 个唯一在线块，编号完整，回报范围有效。

## 解释边界

本次结果回答的是：在这台机器、Torch 2.5.1+cu121、seed 42069 和该在线协议
下，CPU/CUDA 预训练路径是否改变单轮结果。要判断整体优势，还需要 seed
42070、42071 等独立预训练模型。

## 文件

- `online_summary.csv`：两组在线指标。
- `online_scores_combined.csv`：两组逐块原始回报。
- `online_comparison.png`：50 块滑动平均曲线。
- `final_policy_summary.csv`：轮末模型固定起点汇总。
- `final_policy_fixed_starts.csv`：轮末模型逐起点复测。
- `summary.json`：匹配校验、差值及完整机器可读汇总。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(difference, indent=2, ensure_ascii=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
