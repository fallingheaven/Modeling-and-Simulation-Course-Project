# 2026-11-12 旧版代码快照

这里的 `train.py`、`dataset_utils.py`、`mountaincar_core.py` 保持原样，
对应 `results/author_sequential_3000_cpu/` 的 -46363.4 实验。
其 SHA-256 可与该结果目录的 `input_hashes.json` 比较。

历史结果中的绝对路径来自搬入 Git 仓库前的工作目录，保留用于追溯。
新主线训练代码已修改，不能用旧结果证明新协议的性能。

若需要重跑原始实现，在 `loro_mountaincar` 目录执行：

```powershell
python baselines/20261112_legacy/train.py --method loro --runs 5 --pretrain-steps 3000 --device cpu --output-dir results/legacy_snapshot_rerun
```

旧脚本不支持恢复，也不保护已有输出目录；务必使用新的输出目录。
