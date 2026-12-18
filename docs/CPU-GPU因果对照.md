# CPU/GPU 预训练因果对照

预注册日期：2026-11-22

## 研究问题

在完全相同的软件环境、数据、随机种子、预训练预算和在线协议下，CPU 与
CUDA 预训练产生的权重及单轮 5990 块在线结果是否不同？

本实验只估计“计算设备路径”的影响，不试图区分 GPU 型号、驱动或其他硬件
差异。结果不能直接推广为 GPU 通常优于 CPU。

## 预注册处理

| 项目 | C1 | C2 |
|---|---|---|
| 预训练设备 | CPU | CUDA 0 |
| Python | 3.10.19 | 3.10.19 |
| PyTorch | 2.5.1+cu121 | 2.5.1+cu121 |
| CUDA | 同一构建 | 12.1 |
| d3rlpy | 2.6.1 | 2.6.1 |
| NumPy | 2.2.6 | 2.2.6 |
| 数据 | Qwen2.5-7B MountainCar | 相同文件及 SHA-256 |
| 预训练 episode | 10 | 10 |
| 预训练步数 | 3000 | 3000 |
| seed | 42069 | 42069 |
| 线程 | 1 | 1 |
| 在线入口 | `reproduce_long_horizon.py` | 相同 |
| 在线设备与协议 | CPU、author | 相同 |
| 在线块数 | 5990 | 5990 |

正式对照不启用 `--deterministic`，使默认执行路径与已完成的 seed 42069 GPU
结果保持一致。两组的参数 `deterministic` 必须记录为 false。已完成的同 seed
GPU 三次重复证明当前 CUDA 预训练在默认模式下逐位可重复。

## 指标与判定

权重层固定报告：

- 模型 SHA-256；
- Q 网络参数最大和平均绝对差；
- 10000 个固定随机状态的动作一致率；
- 64 个固定起点的成功数和回报。

在线层固定报告：

- 第一轮 5990 块累计回报；
- 首次改善块；
- 改善块数；
- 最后 100 块回报均值；
- 训练期间是否到达目标与轮末检查点表现分开解释。

若两组权重逐位相同，在线差异不应归因于设备。若权重不同，只报告本次共同
软件环境和 seed 42069 下的设备路径差异；需要多个独立 seed 才能讨论方法的
整体优势。

## 输入与输出

- CPU 权重：`loro_mountaincar/results/device_control/pretrain_cpu_seed42069`
- CUDA 权重：`loro_mountaincar/results/device_control/pretrain_cuda_seed42069`
- 在线结果：`loro_mountaincar/results/device_control/online_cpu_seed42069`
- 在线结果：`loro_mountaincar/results/device_control/online_cuda_seed42069`
- 对照报告：`loro_mountaincar/results/device_control/comparison`

所有目录均新建；不覆盖历史结果。

## 结果（2026-11-22）

权重层：CPU 模型 SHA-256 为
`1dc4e88a3d8723bf3dafc21ea67166f74e90bcb64d7cd511262bb0943df142d2`，
CUDA 模型为
`b7a6f142d5e13f6f96e43efe6aee711a2a90159a351160343235df5724d578fd`。
参数最大绝对差为 `9.6466e-5`，平均绝对差为 `6.4045e-8`；10000 个固定随机
状态中有 2 个动作不同，动作一致率 99.98%。两个初始权重在 64 个固定起点
上均为 0/64，成功数和回报相同。

在线层：两组均完成一轮 5990 块，首次在线分叉在第 607 块。CPU 预训练组
累计回报为 `-1198000.0`，5990 块全部为 `-200`，轮末固定起点仍为 0/64。
CUDA 预训练组累计回报为 `-889114.0`，第 607 块首次改善，共改善 4153 块，
最后 100 块均值为 `-130.53`，轮末固定起点成功数为 64/64。

结论：在本环境、seed 42069 和该在线协议下，预训练设备产生的小数值差被
在线强化学习放大，导致学习与不学习两种轨迹。该现象不能解释为 GPU 普遍
优于 CPU；下一步必须使用 seed 42070、42071 检验跨种子稳定性。

完整报告：
[`loro_mountaincar/results/device_control/comparison/REPORT.zh-CN.md`](../loro_mountaincar/results/device_control/comparison/REPORT.zh-CN.md)。
