"""Compare matched CPU and CUDA pretraining runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_pretrain_repeats import (actions_for, fixed_start_results,
                                      load_model, parameter_difference,
                                      random_states, sha256)
from experiment_state import atomic_csv, atomic_json


ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "results/device_control"
DEFAULT_CPU = CONTROL / "pretrain_cpu_seed42069"
DEFAULT_CUDA = CONTROL / "pretrain_cuda_seed42069"
DEFAULT_OUT = CONTROL / "pretrain_comparison"


def read_run(directory: Path):
    model_path = directory / "model.d3"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return model_path, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-dir", type=Path, default=DEFAULT_CPU)
    parser.add_argument("--cuda-dir", type=Path, default=DEFAULT_CUDA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    cpu_dir, cuda_dir = args.cpu_dir.resolve(), args.cuda_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")

    cpu_path, cpu_meta = read_run(cpu_dir)
    cuda_path, cuda_meta = read_run(cuda_dir)
    assert cpu_meta["device"] == "cpu", cpu_meta["device"]
    assert cuda_meta["device"] == "cuda:0", cuda_meta["device"]
    assert cpu_meta["deterministic"] is cuda_meta["deterministic"] is False

    cpu_config, cuda_config = dict(cpu_meta["config"]), dict(cuda_meta["config"])
    for config in (cpu_config, cuda_config):
        config.pop("output_dir")
    cpu_device = cpu_config.pop("device")
    cuda_device = cuda_config.pop("device")
    assert cpu_config == cuda_config, (cpu_config, cuda_config)
    assert (cpu_device, cuda_device) == ("cpu", "cuda:0")

    cpu_fingerprint, cuda_fingerprint = (
        dict(cpu_meta["fingerprint"]),
        dict(cuda_meta["fingerprint"]),
    )
    for fingerprint in (cpu_fingerprint, cuda_fingerprint):
        fingerprint.pop("deterministic_requested", None)
    assert cpu_fingerprint == cuda_fingerprint

    cpu_model, cuda_model = load_model(cpu_path), load_model(cuda_path)
    states = random_states()
    cpu_actions = actions_for(cpu_model, states)
    cuda_actions = actions_for(cuda_model, states)
    action_agreement = float(np.mean(cpu_actions == cuda_actions))
    max_diff, mean_diff = parameter_difference(cpu_model, cuda_model)

    cpu_fixed = fixed_start_results(cpu_model, "CPU")
    cuda_fixed = fixed_start_results(cuda_model, "CUDA")
    fixed = pd.concat([cpu_fixed, cuda_fixed], ignore_index=True)
    fixed_keys = ["seed", "start", "success", "reward"]
    pd.testing.assert_frame_equal(
        cpu_fixed[fixed_keys].reset_index(drop=True),
        cuda_fixed[fixed_keys].reset_index(drop=True),
        check_exact=True,
    )

    comparison = pd.DataFrame(
        [
            {
                "first": "CPU",
                "second": "CUDA",
                "cpu_model_sha256": sha256(cpu_path),
                "cuda_model_sha256": sha256(cuda_path),
                "sha_equal": sha256(cpu_path) == sha256(cuda_path),
                "max_abs_parameter_diff": max_diff,
                "mean_abs_parameter_diff": mean_diff,
                "random_states": len(states),
                "action_agreement": action_agreement,
                "different_actions": int(np.count_nonzero(cpu_actions != cuda_actions)),
                "cpu_fixed_start_successes": int(cpu_fixed.success.sum()),
                "cuda_fixed_start_successes": int(cuda_fixed.success.sum()),
                "fixed_start_trials": len(cpu_fixed),
                "fixed_start_return_max_diff": 0.0,
            }
        ]
    )

    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "pretrain_pair.csv", comparison)
    atomic_csv(out / "fixed_starts.csv", fixed)
    atomic_json(
        out / "summary.json",
        {
            "scope": "matched CPU/CUDA pretraining control; seed 42069 only",
            "same_config_except_device": True,
            "same_fingerprint_except_deterministic_label": True,
            "comparison": comparison.to_dict(orient="records")[0],
            "cpu_metadata": cpu_meta,
            "cuda_metadata": cuda_meta,
        },
    )

    row = comparison.iloc[0]
    exact = (
        row.sha_equal
        and row.max_abs_parameter_diff == 0
        and row.action_agreement == 1
    )
    interpretation = (
        "CPU 与 CUDA 的预训练权重逐位相同，固定种子的预训练路径没有产生"
        "可检测的设备差异。"
        if exact
        else
        "CPU 与 CUDA 的预训练权重存在数值差异，但变化很小；这符合两种设备"
        "采用不同浮点计算路径的预期。差异是否影响在线训练仍由 5990 块结果判断。"
    )
    report = f"""# CPU/CUDA 预训练受控对照

更新日期：2026-11-22

## 结论

{interpretation}

两组使用相同 Python、PyTorch、CUDA、d3rlpy、NumPy、数据、seed 42069、
10 个预训练 episode、3000 步和相同 DDQN 参数。配置校验、数据哈希、源码
哈希和依赖版本均一致，唯一处理变量为 `device=cpu` 与 `device=cuda:0`。

## 权重比较

| 指标 | 结果 |
|---|---:|
| CPU 模型 SHA-256 | `{row.cpu_model_sha256}` |
| CUDA 模型 SHA-256 | `{row.cuda_model_sha256}` |
| SHA 相同 | {row.sha_equal} |
| Q 网络参数最大绝对差 | {row.max_abs_parameter_diff:.12g} |
| Q 网络参数平均绝对差 | {row.mean_abs_parameter_diff:.12g} |
| 随机状态动作一致率 | {row.action_agreement:.6%} |
| 不同动作数 | {row.different_actions} / {row.random_states} |
| CPU 固定起点成功数 | {row.cpu_fixed_start_successes} / {row.fixed_start_trials} |
| CUDA 固定起点成功数 | {row.cuda_fixed_start_successes} / {row.fixed_start_trials} |
| 固定起点最大回报差 | {row.fixed_start_return_max_diff:.12g} |

## 解释边界

本对照只覆盖 seed 42069、当前 RTX 4090、当前 CUDA/驱动和这组依赖。它
不能证明 CPU 或 GPU 在其他环境下具有普遍优势，也不能替代独立 seed 重复。
在线训练的后续验证必须从这两个冻结权重出发，适用同一个入口、在线 seed、
author 评估协议，并各运行一轮 5990 块。

## 文件

- `pretrain_pair.csv`：一行汇总的权重对照。
- `fixed_starts.csv`：CPU/CUDA 模型在 64 个固定起点上的逐局结果。
- `summary.json`：完整元数据、指纹和比较结果。
"""
    (out / "REPORT.zh-CN.md").write_text(report, encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"Report: {out / 'REPORT.zh-CN.md'}")


if __name__ == "__main__":
    main()
