# MountainCar LORO 复现

当前主线默认使用 `author` 评估协议；2026-11-12 的 -46363.4 结果来自旧版。
历史结果保留在 `results/author_sequential_3000_cpu/`，旧代码快照位于
`baselines/20261112_legacy/`。新版三组五轮实验已全部完成：共享 LORO -59989.4、
独立 LORO -59385.4、纯在线 DDQN -59996.4，尚未稳定复现论文收益。
详见 [三组对比报告](results/author_protocol_comparison/REPORT.zh-CN.md)。
使用作者公开的 7B/3000 步权重完成五轮 5990 块长训练后，累计回报为
**-48762.0**；作者缓存为 **-45453.2**。第 3-5 轮已基本接近作者水平，
详见 [作者预训练长训练报告](results/author_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md)。
在 RTX 4090 上重新执行 3000 步预训练后，同一在线流程累计回报为
**-43688.4**，数值上超过作者缓存；详见
[GPU 预训练长训练报告](results/gpu_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md)。

## 环境

在本机仓库根目录执行以下命令，复用旧版全 GPU 基准的环境及在线线程数。

```powershell
conda activate wsy
cd loro_mountaincar
$env:PYTHONPATH = (Resolve-Path .runs/gpu_deps).Path
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
```

新机器可用 `environment.yml` 创建并激活 `loro-mountaincar-gpu251` 环境。该环境直接安装 GPU 依赖，`.runs/gpu_deps` 仅用于本机已有的 `wsy` 环境。
当前验证环境为 Python 3.10.19、d3rlpy 2.6.1、Torch 2.5.1+cu121、
CUDA 12.1、NumPy 2.2.6、Gymnasium 0.29.1。完整依赖见仓库中的
`requirements-gpu.lock.txt` 和 `requirements-gpu-overlay.lock.txt`。
正式消融只接受 CUDA；`train.py` 默认 `--device cuda`，不会回退到 CPU。
Gym 环境本身仍由 CPU 执行，但 DDQN 预训练和在线更新在 GPU 上完成。

## 两种运行协议

| 设置 | author（默认） | legacy |
|---|---|---|
| 评估环境 | 训练环境 | 单独的评估环境 |
| 评估器 | d3rlpy EnvironmentEvaluator | 原本地贪心评估函数 |
| 评估时 NumPy RNG 调用 | 保留作者评估器行为 | 不新增随机调用 |
| LORO 在线阶段开始 | 预训练后重新设种子 | 接续预训练的随机状态 |
| 共享模型各轮之间 | 不重新设种子 | 不重新设种子 |

两种协议均默认顺序复用同一 LORO 模型。`--independent-seeds` 则每轮重新
预训练、使用 `seed + run_index`。共享轮次的 CSV 种子字段记录同一个初始种子。
默认预训练仍为 1000 步；检验 3000 步配置必须显式指定。

本项目按方法单独运行，没有复刻作者完整脚本中其他实验提前消耗的全局随机状态。
具体边界见 [新版验证记录](../docs/新版训练流程验证.md)。

## 运行

输出目录必须为空或不存在，避免覆盖历史结果。不要先在输出目录里建立日志文件。

```powershell
python train.py --smoke --device cuda --output-dir outputs_smoke_author

# 本地标准实验（seed 42069，先建数据集再设种子，一段 5,990 个在线块）
python run_gpu_ablation.py --method llm-author-shift --seed 42069 --blocks 5990 --output-dir results/standard_gpu251_seed42069

# 新版：五轮共享模型
python train.py --protocol author --method loro --runs 5 --pretrain-steps 3000 --device cuda --output-dir results/gpu_protocol_3000

# 同预训练步数、独立模型对照
python train.py --protocol author --method loro --runs 5 --pretrain-steps 3000 --independent-seeds --device cuda --output-dir results/gpu_independent_3000

# 独立纯在线 DDQN 对照
python train.py --protocol author --method on-policy --runs 5 --device cuda --output-dir results/gpu_on_policy

# 从明确的外部 .d3 权重开始五轮 × 300 点
python train.py --protocol author --method loro --runs 5 --episodes 300 --pretrained-model path/to/model.d3 --device cuda --output-dir results/gpu_ablation_300/loro__seed42069
```

其他方法有 `llm-only`、`random-only`、`random-pretrain`、
`on-policy-pretrain`、`loro-mix`。
`llm-only` 会循环使用作者已有轨迹回报，并非新调用 LLM。
`on-policy-pretrain` 先用在线 DDQN 采集 10 个 episode，再用这些轨迹从零
离线预训练一个新的 DDQN。
6000 点三种子长预算比较显示当前实现尚未复现 LLM 数据预训练优于
random/on-policy 数据预训练，详见 `../docs/后续实验计划.md`。
重新采集数据的入口是 `collect_llm_data.py`，需额外安装 `requirements-llm.txt`。

`--pretrained-model` 只接受 d3rlpy `.d3` DoubleDQN 权重，并且只用于
`method=loro` + `author` 协议。加载时会校验 batch size、gamma、学习率和
target update interval 与命令配置完全一致，避免元数据与实际训练配置不一致。
权重旁必须有预训练 `metadata.json`，其中 seed、episode 数、预训练步数、
数据哈希和模型哈希必须与当前命令及输入一致。源权重 SHA-256 会进入输入指纹。
共享模式只加载一次并顺序复用；独立模式每轮重新加载原始权重并使用
`seed + run_index`。

跨独立权重汇总：

```powershell
python aggregate_results.py results/online_300/loro__seed42069 `
  results/online_300/loro__seed42070 `
  --label loro --expected-episodes 300 --require-gpu `
  --output-dir results/comparisons/figure3_loro
```

每个输入目录代表一个独立权重单位。目录内共享模型的五轮先汇总为该权重的
一轮均值，再跨权重计算均值和样本标准差，不会把五轮相关样本当成五个独立 seed。
汇总前会验证 300 点编号、phase、逐轮模型、元数据、源码/数据/权重哈希。

## 逐轮保存与恢复

- `round_01.csv` 等：每个已完成轮次的原始曲线。
- `models/round_01.d3` 等：每轮结束时可加载的模型。
- `checkpoint.pkl`：最后完整轮次的模型、优化器、环境和 RNG 状态，以及曲线。
- `curve_points.csv`、`curve_summary.csv`、`run_summary.csv`、`metadata.json`：
  每完成一轮就更新；metadata 标记 `partial` 或 `complete`。
- `mountaincar_curves.png`：正常结束或主动分轮停止时绘制。

恢复使用原参数和相同输出目录，仅增加 `--resume`：

```powershell
python train.py --protocol author --method loro --runs 5 --pretrain-steps 3000 --device cuda --output-dir results/gpu_protocol_3000 --resume
```

`--stop-after-runs 1` 可在完成第一轮后正常结束，以后用上述命令继续。
中断在一轮中间时会重跑该轮，不是逐步恢复。检查点使用原子替换，恢复时校验
代码、数据、配置、依赖、设备和线程数。仅加载自己生成的可信 pickle 检查点。
模型与检查点被 Git 忽略；旧结果没有新检查点，无法直接恢复。

## 结果来源

| 目录 | 来源 | LORO 累计回报均值 |
|---|---|---:|
| results/author_protocol_3000_cpu | 本地新版、3000 步、共享模型 | -59989.4 |
| results/author_independent_3000_cpu | 本地新版、3000 步、独立模型 | -59385.4 |
| results/author_on_policy_cpu | 本地新版、纯在线 DDQN | -59996.4 |
| results/author_pretrain_7b_3000_5990_cpu | 作者预训练、五轮 5990 块 | -48762.0 |
| results/gpu_pretrain_7b_3000_5990_cpu | GPU 重新预训练、五轮 5990 块 | -43688.4 |
| results/author_sequential_3000_cpu | 本地旧版、3000 步、共享模型 | -46363.4 |
| results/independent_seeds | 本地旧版、1000 步、独立模型 | -60000.0 |
| results/official_cache_reference_3000 | 作者缓存前段重画 | -45453.2 |
| results/official_cache_reference_1000 | 作者缓存前段重画 | -51611.6 |

作者 3000 步缓存每轮含 5990 个在线点，参考图只取前 290 点；后续轮次可能继承
更长的训练历史。缓存缺少完整生成元数据，不能仅凭数值接近认定训练量一致。
旧版与新版协议不同，历史结果不能直接归属于新版。
作者预训练长训练使用 `baselines/author_pretrain_exact_v1/` 中冻结的源码和
权重快照；该目录记录外部权重来源、SHA-256 以及 CPU/GPU 和随机历史边界。

```powershell
# 仅重画缓存，不进行训练
python plot_reference_cache.py --pretrain-steps 3000 --output-dir outputs_reference_3000
# 比较已完成的旧版与缓存，并检查缓存长度
python compare_author_run.py results/author_sequential_3000_cpu
# 测试
python -m pytest -q
```

历史 JSON 中的绝对路径保留原始运行位置作为来源记录。结果与限制详见
[本地实验报告](results/author_sequential_3000_cpu/REPORT.zh-CN.md)。
作者实现与数据来源：[LORO-legacy](https://github.com/duongnhatthang/LORO-legacy)。
