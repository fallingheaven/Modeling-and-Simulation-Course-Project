# MountainCar 作者权重的五段 GPU 复现

2026 年 12 月 10 日完成 29,950 个在线块，Figure 2 五段均值为 −56,379.8，作者缓存为 −45,453.2。[结题报告](REPORT.zh-CN.md) · [最终训练状态](progress.json)

## 实验设计

从作者的 DoubleDQN pickle 直接恢复在线网络、目标网络、Adam 和已经完成的 3000 次梯度更新。数据文件前 10 局各回报 −200。每段新建空 replay buffer，连续调用 5990 次“训练 200 环境步，再用训练环境评估一局”。同一模型、优化器、环境、explorer 和随机数流跨段延续。模型实际使用的 target update interval 为 200，来自已加载权重。起始 seed 是 42069，未重放作者脚本中目标条件之前的实验。

Figure 2 对每段取前 290 个在线评估点，接在 10 个 Qwen 回报之后，再对五段逐位置取平均。这五段共享训练历史。完整预算是 29,950 个在线块、5,990,000 个训练环境步。

本次环境另做了两个 3 块短段的恢复验证。连续运行与段间重启的逐块回报、在线网络、目标网络、Adam 状态及保存的随机数状态完全一致。[恢复验证记录](resume_validation.json)

## 实际环境

- Python 3.10.22，PyTorch 2.2.1+cu121，Gymnasium 0.29.1，NumPy 1.26.4，SciPy 1.12.0，d3rlpy 2.6.1。
- GPU 为 RTX 4090，驱动 576.02。Torch 报告 CUDA 12.1、cuDNN 8.8.1，在线网络和目标网络位于 cuda:0。
- 逐包对照包含作者 requirements、Poetry 锁文件、旧 GPU 环境和本次运行环境。[环境比较](environment_comparison.json) · [实际加载的模型和环境参数](runtime.json) · [作者环境的证据与限制](../../../docs/作者原始流程与复现边界.md)
- 起始 pickle 的 SHA-256 为 `2521dc2988daf967e0945692a7e3deeae7dfeed3b1b4d69d57a3c921c6f9a43c`，来自作者 coverage 分支。运行源码保存在 [source](source)。[权重来源](pretrained_source.json)

## 本机重跑

在 `loro_mountaincar` 下使用 PowerShell。重跑需指定新的输出目录；恢复本次运行时使用原输出目录并在同一命令末尾加 `--resume`。

```powershell
$env:PYTHONPATH = ('.runs/torch221_cu121','.runs/scipy112','.runs/author221_aux' | ForEach-Object { (Resolve-Path $_).Path }) -join [IO.Path]::PathSeparator
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
& '../../loro_mountaincar/.conda/loro-mountaincar/python.exe' reproduce_long_horizon.py --protocol author --device cuda --seed 42069 --blocks 5990 --stop-after-rounds 5 --output-dir results/author_7b_3000_shared_5990_cuda_torch221_repeat
```
