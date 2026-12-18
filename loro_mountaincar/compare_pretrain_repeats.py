"""Compare same-seed pretraining repeats without treating them as independent seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import d3rlpy
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
DEFAULT_REPEAT_DIR = ROOT / "results/pretrain_gpu_repeat"
DEFAULT_RUNS = [
    DEFAULT_REPEAT_DIR / "seed42069-run1/model.d3",
    DEFAULT_REPEAT_DIR / "seed42069-run2/model.d3",
    DEFAULT_REPEAT_DIR / "seed42069-run3/model.d3",
]
DEFAULT_OUT = DEFAULT_REPEAT_DIR / "comparison"
DEFAULT_REFERENCE = ROOT / "results/pretrain_7b_3000_gpu/model.d3"
PROBE_SEEDS = range(100000, 100064)
N_RANDOM_STATES = 10_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path: Path):
    # Loading on CPU also makes the comparison independent of the training device.
    return d3rlpy.load_learnable(str(path), device="cpu")


def parameter_difference(first, second) -> tuple[float, float]:
    left = first.impl.q_function.state_dict()
    right = second.impl.q_function.state_dict()
    if left.keys() != right.keys():
        raise AssertionError("Model state-dict keys differ")

    max_abs = 0.0
    absolute_sum = 0.0
    value_count = 0
    for name in left:
        a = left[name].detach().float().cpu()
        b = right[name].detach().float().cpu()
        if a.shape != b.shape:
            raise AssertionError(f"Model tensor shape differs: {name}")
        delta = torch.abs(a - b)
        if delta.numel():
            max_abs = max(max_abs, float(delta.max()))
            absolute_sum += float(delta.sum())
            value_count += delta.numel()
    return max_abs, absolute_sum / value_count if value_count else 0.0


def random_states(seed: int = 20261122) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-1.2, 0.6, size=N_RANDOM_STATES)
    velocities = rng.uniform(-0.07, 0.07, size=N_RANDOM_STATES)
    return np.column_stack([positions, velocities]).astype(np.float32)


def actions_for(model, states: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(states), dtype=np.int64).reshape(-1)


def fixed_start_results(model, label: str) -> pd.DataFrame:
    env = gym.make("MountainCar-v0")
    rows = []
    try:
        for seed in PROBE_SEEDS:
            obs, _ = env.reset(seed=seed)
            start = peak = float(obs[0])
            reward_sum = 0.0
            actions = [0, 0, 0]
            while True:
                action = int(model.predict(obs[None, :])[0])
                actions[action] += 1
                obs, reward, reached_goal, timed_out, _ = env.step(action)
                peak = max(peak, float(obs[0]))
                reward_sum += reward
                if reached_goal or timed_out:
                    break
            rows.append(
                {
                    "run": label,
                    "seed": seed,
                    "start": start,
                    "peak": peak,
                    "success": reached_goal,
                    "reward": reward_sum,
                    "left": actions[0],
                    "coast": actions[1],
                    "right": actions[2],
                }
            )
    finally:
        env.close()
    return pd.DataFrame(rows)


def build_report(runs: pd.DataFrame, pairwise: pd.DataFrame,
                 reference: dict | None) -> str:
    run_lines = [
        "| 重复 | 模型 SHA-256 | 文件大小（字节） |",
        "|---|---:|---:|",
    ]
    for row in runs.itertuples(index=False):
        run_lines.append(f"| {row.label} | `{row.sha256}` | {row.bytes} |")

    pair_lines = [
        "| 比较 | SHA 相同 | 最大参数差 | 平均绝对参数差 | 动作一致率 | "
        "固定起点成功数一致 | 固定起点最大回报差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pairwise.itertuples(index=False):
        pair_lines.append(
            f"| {row.first} vs {row.second} | {row.sha_equal} | "
            f"{row.max_abs_parameter_diff:.12g} | "
            f"{row.mean_abs_parameter_diff:.12g} | "
            f"{row.action_agreement:.6%} | {row.fixed_start_success_match} | "
            f"{row.fixed_start_return_max_diff:.12g} |"
        )

    all_equal = bool(
        pairwise.sha_equal.all()
        and pairwise.max_abs_parameter_diff.eq(0).all()
        and pairwise.action_agreement.eq(1).all()
        and pairwise.fixed_start_success_match.all()
        and pairwise.fixed_start_return_max_diff.eq(0).all()
    )
    if all_equal:
        conclusion = (
            "在这台机器、当前依赖和当前运行条件下，三次同 seed GPU 预训练"
            "产生逐位相同的模型。没有观察到由 CUDA 调度引起的预训练权重漂移。"
        )
    else:
        conclusion = (
            "三次同 seed GPU 预训练并非逐位相同，说明当前环境存在可观测的"
            "非确定性。后续在线结果必须保留重复运行，并报告分布而不是只报单次值。"
        )

    reference_line = ""
    if reference:
        reference_line = (
            f"\n历史 seed 42069 模型 `{reference['path']}` 的 SHA-256 为 "
            f"`{reference['sha256']}`，与三次新运行"
            f"{'相同' if reference['matches_all'] else '不完全相同'}。\n"
        )

    return f"""# seed 42069 GPU 预训练重复性报告

更新日期：2026-11-22

## 结论

{conclusion}
{reference_line}
这只能证明“同 seed 可重复”，不能证明 seed 42069 在独立随机初始化下具有
稳定优势。三次同 seed 运行不是三个独立种子，也不能用于估计不同种子间的方差。

## 环境

- GPU：NVIDIA GeForce RTX 4090
- CUDA：12.1
- PyTorch：2.5.1+cu121
- d3rlpy：2.6.1
- NumPy：2.2.6
- `torch.get_num_threads()`：1

## 三次模型

{chr(10).join(run_lines)}

## 两两比较

{chr(10).join(pair_lines)}

动作一致率使用固定的 10000 个环境状态：位置在 `[-1.2, 0.6]`、速度在
`[-0.07, 0.07]` 内均匀抽样。固定起点使用 Gymnasium 种子 100000 至 100063。

## 解释边界

1. 当前结果支持同 seed 预训练在本环境中逐位复现。
2. 它没有回答 seed 42070、42071 是否能保持相同性能。
3. 尚未重复 5990 块在线训练；在线训练的重复性需要单独验证。
4. 更换 Torch、CUDA、驱动、GPU 型号或相关算子实现后，仍应重新执行本检查。

## 文件

- `repeat_runs.csv`：各次模型哈希与元数据。
- `pairwise.csv`：参数、动作和固定起点比较。
- `fixed_starts.csv`：每个模型在 64 个固定起点上的逐局结果。
- `summary.json`：机器可读结论和检查参数。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append",
                        help="Repeat model path; defaults to the three seed42069 runs")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Optional historical seed42069 model")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    run_paths = args.run or DEFAULT_RUNS
    if len(run_paths) < 2:
        raise ValueError("At least two repeat models are required")
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    run_rows = []
    models = []
    for index, model_path in enumerate(run_paths, start=1):
        model_path = model_path.resolve()
        metadata_path = model_path.parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        label = model_path.parent.name
        run_rows.append(
            {
                "label": label,
                "model_path": str(model_path),
                "sha256": sha256(model_path),
                "bytes": model_path.stat().st_size,
                "seed": metadata["config"]["seed"],
                "pretrain_steps": metadata["config"]["pretrain_steps"],
                "device": metadata["device"],
                "created_at": metadata["created_at"],
            }
        )
        models.append(load_model(model_path))

    runs = pd.DataFrame(run_rows)
    states = random_states()
    predictions = [actions_for(model, states) for model in models]
    fixed_frames = []
    for row, model in zip(run_rows, models, strict=True):
        fixed_frames.append(fixed_start_results(model, row["label"]))
    fixed_starts = pd.concat(fixed_frames, ignore_index=True)

    pairwise_rows = []
    first_label = run_rows[0]["label"]
    first_fixed = fixed_frames[0]
    for index in range(1, len(run_rows)):
        row = run_rows[index]
        current_fixed = fixed_frames[index]
        max_diff, mean_diff = parameter_difference(models[0], models[index])
        pairwise_rows.append(
            {
                "first": first_label,
                "second": row["label"],
                "sha_equal": run_rows[0]["sha256"] == row["sha256"],
                "max_abs_parameter_diff": max_diff,
                "mean_abs_parameter_diff": mean_diff,
                "action_agreement": float(
                    np.mean(predictions[0] == predictions[index])
                ),
                "fixed_start_success_match": bool(
                    first_fixed.success.equals(current_fixed.success)
                ),
                "fixed_start_return_max_diff": float(
                    np.max(np.abs(first_fixed.reward.to_numpy()
                                  - current_fixed.reward.to_numpy()))
                ),
            }
        )
    pairwise = pd.DataFrame(pairwise_rows)

    reference = None
    if args.reference and args.reference.exists():
        reference_sha = sha256(args.reference)
        reference = {
            "path": str(args.reference.resolve()),
            "sha256": reference_sha,
            "matches_all": all(reference_sha == item for item in runs.sha256),
        }

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "repeat_runs.csv", runs)
    atomic_csv(out / "pairwise.csv", pairwise)
    atomic_csv(out / "fixed_starts.csv", fixed_starts)
    atomic_json(
        out / "summary.json",
        {
            "scope": "same-seed repeatability audit; not independent seeds",
            "random_probe_states": N_RANDOM_STATES,
            "fixed_start_seeds": [PROBE_SEEDS.start, PROBE_SEEDS.stop - 1],
            "runs": runs.to_dict(orient="records"),
            "pairwise": pairwise.to_dict(orient="records"),
            "reference": reference,
        },
    )
    (out / "REPORT.zh-CN.md").write_text(
        build_report(runs, pairwise, reference), encoding="utf-8"
    )
    print(pairwise.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
