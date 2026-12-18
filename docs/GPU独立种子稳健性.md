# GPU 独立预训练种子稳健性

预注册日期：2026-11-22

## 目的

判断 seed 42069 下“CUDA 预训练后第一轮在线训练能够持续学习”的现象，是否
能扩展到 seed 42070 和 42071。三个 seed 都使用独立 GPU 预训练模型；同一
seed 的三次重复性检查不能替代本实验。

## 实验设置

| 项目 | 设置 |
|---|---|
| GPU | RTX 4090 |
| Python | 3.10.19 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| d3rlpy | 2.6.1 |
| NumPy | 2.2.6 |
| 数据 | Qwen2.5-7B MountainCar 30 episode 文件前 10 episode |
| 预训练 | 3000 steps，DDQN 论文参数 |
| 在线设备 | CPU，单线程 |
| 在线协议 | author |
| 每 seed 在线预算 | 一轮 5990 块 |
| seed | 42069、42070、42071 |

每个 seed 的预训练 seed 和在线 seed 相同。主指标预先固定为完整轮累计回报、
首次改善块、改善块数、最后 100 块均值和轮末模型在 64 个固定起点上的成功数。

## 运行异常

seed 42071 在默认 CUDA 异步执行模式下，连续两次在第一个训练 epoch 前以
Windows 状态 `0xC0000409` 崩溃。设置 `CUDA_LAUNCH_BLOCKING=1` 后完整训练
成功，再次执行得到相同模型 SHA-256。因此正式 42071 权重在该同步模式下
生成，并把异常作为环境事实单独记录。该设置只同步 kernel 完成，不改变模型、
数据、seed、优化器或在线协议。

## 输出

- `results/seed_robustness/pretrain_seed42070/`
- `results/seed_robustness/pretrain_seed42071/`
- `results/seed_robustness/online_seed42070/`
- `results/seed_robustness/online_seed42071/`
- `results/seed_robustness/comparison/`

seed 42069 使用已完成的
`results/device_control/online_cuda_seed42069/`。该运行早于在线入口增加
`--seed` 参数；后续代码变化只增加参数传递和来源元数据，不改变训练实现，
报告中保留 runner 哈希差异。

## 结果（2026-11-22）

| seed | 累计回报 | 首次改善块 | 改善块数 | 最后 100 块均值 | 轮末固定起点 |
|---:|---:|---:|---:|---:|---:|
| 42069 | -889114.0 | 607 | 4153 | -130.53 | 64/64 |
| 42070 | -815434.0 | 272 | 5502 | -135.57 | 64/64 |
| 42071 | -902496.0 | 343 | 3836 | -125.23 | 64/64 |

三种子累计回报均值为 `-869014.7`，样本标准差为 `46882.1`；最后 100 块
均值均值为 `-130.44`，样本标准差为 `5.17`。三组都学会了 MountainCar，
轮末固定起点均为 64/64，说明 seed 42069 的学习现象并非单一种子的偶然
轨迹。

但三种子的 Figure 2 前 300 点仍几乎没有改善：42069 和 42071 均为
`-60000`，42070 为 `-59891`。因此不能用论文短窗口的 `-60000` 否定 5990
块后形成的有效策略，也不能用长训练结果冒充论文短窗口复现。

完整比较见
[`loro_mountaincar/results/seed_robustness/comparison/REPORT.zh-CN.md`](../loro_mountaincar/results/seed_robustness/comparison/REPORT.zh-CN.md)。

## 补充 CPU 对照（2026-11-23）

仅有 GPU 三种子不能回答“CPU/CUDA 的差异是否跨 seed 持续”。随后补齐了
CPU 的 42070、42071，并使用相同的在线协议各跑一轮 5990 块：

| seed | CPU 累计回报 | CUDA 累计回报 | CUDA - CPU | CPU 轮末 | CUDA 轮末 |
|---:|---:|---:|---:|---:|---:|
| 42069 | -1198000.0 | -889114.0 | 308886.0 | 0/64 | 64/64 |
| 42070 | -1197962.0 | -815434.0 | 382528.0 | 0/64 | 64/64 |
| 42071 | -811351.0 | -902496.0 | -91145.0 | 64/64 | 64/64 |

综上，设备造成的轨迹差异确实跨 seed 存在，CUDA 的最终学会率更稳定（3/3
对 1/3），但累计回报方向并非每个 seed 都偏向 CUDA。完整矩阵见
[`results/device_control_cpu_seeds/comparison/REPORT.zh-CN.md`](../loro_mountaincar/results/device_control_cpu_seeds/comparison/REPORT.zh-CN.md)。
