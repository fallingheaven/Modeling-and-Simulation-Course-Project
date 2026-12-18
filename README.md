# Modeling-and-Simulation-Course-Project

《建模仿真导论》课程项目：复现 LORO 论文的 MountainCar 实验。

**协议入口（新会话先读）：**
[论文 300 点、缓存 5990 点与 6000 点的权威定义](docs/协议确认-300与5990.md)。
`paper_300` 是前 10 个 LLM 回报加前 290 个在线点；`long_5990` 是作者缓存
中 LORO 长轨迹的在线数组长度，不是论文 Figure 2 的总轮数。

**复现边界入口：**
[作者原始流程与我们的复现层级](docs/作者原始流程与复现边界.md)。

## 当前进度

**2026 年 12 月 18 日，复现与改进实验已汇总。** [最终报告](docs/MountainCar复现与改进最终报告.md) · [六页打印版](output/pdf/MountainCar复现与改进最终报告.pdf) · [本地轨迹回放](docs/MountainCar轨迹回放.html) · [45 个条件总索引](loro_mountaincar/results/improvements/mechanism/全部实验索引.md) · [复核命令](loro_mountaincar/results/improvements/mechanism/REPRODUCE.zh-CN.md)

原版 LORO 的早期优势没有稳定复现。改用作者 32B 示范做行为克隆，再接在线 DDQN，十个种子都在第 10 至 19 块达标。清空 Adam 后仍全部达标，前 50 块平均回报仅变化 +0.17 分。改进阶段含 280 条在线曲线，本轮复用了所有离线模型。

### 下载与复核

在 GitHub 上打开[轨迹回放文件](docs/MountainCar轨迹回放.html)，点击 **Download raw file**，再用浏览器打开下载的 HTML。页面自带轨迹数据，可离线比较同一起点下不同训练阶段的动作。

克隆仓库后，在仓库根目录使用已安装 `pypdf` 的 Python 运行以下命令，可独立核对 280 条在线曲线、配对结果、回放统计和六页报告。此项检查无需 GPU、模型权重或网络连接。

```powershell
python -B loro_mountaincar/verify_mechanism_release.py
```

仓库保留了公开示范、实验代码、逐种子数据和评分结果。本机环境、训练日志、网络权重、恢复断点和含权重的备份包保留在本地。若要重新运行模型推理或续训，还需按[复核说明](loro_mountaincar/results/improvements/mechanism/REPRODUCE.zh-CN.md)准备对应的本地存档。

### 发布范围

这里的轨迹来自 MountainCar 仿真。回放按数字对保存动作编号和连续步数，并用原始位置与速度逐步核验。论文图的复现和改进实验分开报告，14B 仅保留此前已完成的历史记录。

本版把旧实验记录中的项目路径改成相对于 `loro_mountaincar/` 的路径。`legacy-local` 代表另一个旧实验目录。运行示例使用已激活环境中的 Python。相关清单按发布文件重新计算 SHA-256，详见[发布前后校验值](loro_mountaincar/results/audits/publication.csv)。实验回报、随机种子、评估起点和动作均保持不变。

### 原版复现记录

**2026 年 12 月 14 日，步骤 4 至 7 已按计划完成。** [MountainCar 复现实验总报告](docs/MountainCar复现实验总报告.md) · [六页打印版](output/pdf/MountainCar复现实验总报告.pdf) · [核对清单](loro_mountaincar/results/step7_gpu251/inventory.json) · [复核命令](loro_mountaincar/results/step5_gpu251/REPRODUCE.zh-CN.md)

LORO 在五个种子的第一个长段结束时共 320/320 次到顶，前 290 块没有稳定领先。原图后四个窗口包含前面长段的训练历史。长程均分相对随机预训练的优势中，90.8% 来自随机组未达标的两个种子。作者时序 `author_shift` 是本地标准组使用的格式，动作前状态 `standard` 另有对照。

最新的[回放池动作顺序消融](loro_mountaincar/results/step5_gpu251/analysis/controls/REPORT.zh-CN.md)已完成。Qwen 原顺序、局内置乱、始终向右三组在第 1,000 块分别到顶 267、135、128 次，每组 320 次。原顺序按前千块平均回报对另两组各 3 胜 2 负。步骤 5 至 7 新增 478 个运行目录、302,070 个在线块，另计 250 个采集引导块。

[12 月 14 日 10:00 新增进展快照](docs/复现新增进展-2026-12-14.md)整理了作者图上高起点的来源、五轮长短预算、特征可读性和待确认条件。

**2026-12-14 [复现进度逐项核对](docs/后续实验计划.md#复现进度核对)**

[步骤 5 作者流程与学习速度](loro_mountaincar/results/step5_gpu251/REPORT.zh-CN.md)区分了长段截窗与每轮实际只训练 290 块。复用首个标准 GPU 段后，五段窗口均分 −45,270.0，作者原图为 −45,453.2。两者的首轮均为 −60,000。LORO 真正短预算的五种子五轮均值为 −59,170.84。将 mix 目标网络间隔统一到 200 后，LORO 全段均分仍高于 mix，但配对胜数降为 2/5。[目标网络控制](loro_mountaincar/results/step5_gpu251/analysis/controls/REPORT.zh-CN.md)

[步骤 6 模型大小、局数与预训练步数](loro_mountaincar/results/step6_gpu251/REPORT.zh-CN.md)覆盖 12 个主条件与 2 个长度对照。[步骤 7 多种子确认](loro_mountaincar/results/step7_gpu251/REPORT.zh-CN.md)的 150 个窗口已核验，复用 40 个，补齐 110 个。7B 二十局 1,000 步组在首轮第 270 块的固定起点到顶数为筛选种子 64/64、新增四个种子 0/256。新增种子的五轮均分低于同局数随机数据 708.55 分。

[步骤 4 五方法 × 五种子 GPU 长程消融](loro_mountaincar/results/comparisons/step4_gpu251_5seed/REPORT.zh-CN.md)已完成 25/25。复用 14 组，新训 8 组，跨版本续训 3 组。LLM 五个种子末模型均为 64/64，累计回报在 5/5 个种子上高于 mix，在 3/5 个种子上高于随机预训练。首段 300 点另表报告。

Figure 2 本地标准组已跑完五段。[步骤 4 五方法 GPU 初筛](loro_mountaincar/results/comparisons/step4_gpu251_seed42069/REPORT.zh-CN.md)已完成 seed 42069，复用四组，仅补训在线策略数据预训练组。LLM 和新增组的末模型均为 64/64，五组首段前 300 点均为 −60,000。下方的结题记录分别对应单项实验。

12 月 12 日完成旧环境单变量对照。标准顺序（先建数据集再设 seed）的段末固定起点结果为 64/64，将设种子移到建数据集前则为 0/64。两组使用相同 seed 42069 和一段 5,990 块预算。[旧环境设种子顺序对照](loro_mountaincar/results/seed_order_42069_torch251/REPORT.zh-CN.md)

**本地标准实验采用早期 RTX 4090 自预训练流程。** 使用作者的 7B 轨迹，按 `author_shift` 建好前 10 局的数据集后设 seed，在 GPU 上从头预训练 DDQN 3,000 步。全 GPU 的 seed 42069 基准跑完 1 段 5,990 块，最后 100 块均值 −132.09，段末固定起点 64/64 到顶。已有的本地自预训练 Figure 2 五段复现沿用这份权重，在线训练在 CPU，五段均值为 −43,688.4。近期 Torch 2.2.1 上的两段重设 seed 实验用于说明抽样顺序的影响。[标准实验与 Figure 2 结果](loro_mountaincar/results/author_7b_3000_shared_5990_cuda_torch221/REPORT.zh-CN.md)

**2026-12-10 结题。** 直接载入作者 7B/3000 权重，在 Torch 2.2.1+cu121 上完成五段连续 GPU 训练，共 5,990,000 个训练环境步。Figure 2 五段均值为 **−56,379.8**，作者缓存为 **−45,453.2**。本地策略在第二段退化，后三段的 17,970 次评估全部为 −200。原始缓存复算成功，本地这次在线训练未重现作者后几段的表现。[结题报告与逐段曲线](loro_mountaincar/results/author_7b_3000_shared_5990_cuda_torch221/REPORT.zh-CN.md)

12 月 11 日已将设种子顺序的单变量对照纳入结题报告。相同轨迹和相同初始权重下，建数据集后重设 seed 改变了预训练的抽样顺序。对 seed 42069，两份本地重训模型在第二段末的固定起点到顶数分别为 0/64（原顺序）和 64/64（重设）。[两段回报曲线与机制验证](loro_mountaincar/results/seed_after_dataset_42069_torch221/REPORT.zh-CN.md)

**Protocol v2.1（2026-12-05）：后续正式预训练和在线 DDQN 训练统一使用
RTX 4090/CUDA。历史 CPU 结果只保留为设备敏感性与实现诊断，不进入 GPU
消融主表。**

GPU smoke 已验证配置为 `--device cuda`，实际输出
`resolved_device=cuda:0`；正式 CLI 已禁止选择 CPU。

- 训练代码、作者发布的数据缓存、本地实验结果已纳入 `loro_mountaincar/`。
- 旧版 CPU 实验：3000 步预训练，五轮顺序复用模型，累计回报均值 **-46363.4**。
- 作者缓存前段重画结果：**-45453.2**。缓存重画不是本地训练。
- 新版默认 `--protocol author`：对齐训练环境上的 d3rlpy 评估器、在线阶段重新设种子，
  支持逐轮模型保存和轮次边界恢复。**三组正式实验已全部完成，尚未稳定复现论文收益**。
- 新版累计回报均值：共享 LORO **-59989.4**、独立 LORO **-59385.4**、
  独立 DDQN **-59996.4**。独立 LORO 的改善主要来自一个种子。
- [新版三组实验报告](loro_mountaincar/results/author_protocol_comparison/REPORT.zh-CN.md)
  包含全部逐轮结果、对比图和验证边界，旧版结果继续单独保留。
- 使用作者公开的 7B/3000 步预训练权重完成五轮、每轮 5990 块的长训练，
  `Figure 2` 累计回报为 **-48762.0**，作者缓存为 **-45453.2**。后四轮已
  基本接近作者，但第 2 轮启动轨迹仍有明显差异。
- [作者预训练长训练报告](loro_mountaincar/results/author_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md)
  包含逐轮数据、权重来源、源码哈希和限制；可复现快照位于
  `loro_mountaincar/baselines/author_pretrain_exact_v1/`。
- 使用 RTX 4090 重新执行 3000 步预训练后，五轮长训练累计回报为
  **-43688.4**，数值上超过作者缓存的 **-45453.2**。曲线轨迹仍有差异，
  详见 [GPU 预训练长训练报告](loro_mountaincar/results/gpu_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md)。
- 2026-11-22 完成 seed 42069 GPU 预训练三次重复性检查：三个新模型及此前的
  本地 GPU 模型 SHA-256 全部相同，参数差为 0，10000 个随机状态的动作一致率
  为 100%，64 个固定起点结果完全一致。详见
  [重复性报告](loro_mountaincar/results/pretrain_gpu_repeat/comparison/REPORT.zh-CN.md)。
- 同一 Torch 2.5.1/NumPy 2.2.6 环境下的 CPU/CUDA 预训练对照已完成。两组
  权重最大参数差仅 `9.65e-5`，动作一致率 99.98%；但相同在线 seed 下，CPU
  单轮 5990 块累计回报为 **-1198000.0**，CUDA 为 **-889114.0**，CUDA 从
  第 607 块开始改善，轮末固定起点成功数为 64/64，CPU 为 0/64。该结果只覆盖
  seed 42069，详见
  [CPU/CUDA 因果对照报告](loro_mountaincar/results/device_control/comparison/REPORT.zh-CN.md)。
- 独立 GPU 预训练种子 42069、42070、42071 均完成一轮 5990 块在线训练，
  3/3 都出现学习，轮末固定起点均为 **64/64**。累计回报均值为
  **-869014.7**、样本标准差 46882.1；最后 100 块均值均值为 **-130.44**、
  样本标准差 5.17。详见
  [三种子稳健性报告](loro_mountaincar/results/seed_robustness/comparison/REPORT.zh-CN.md)。
- 已补齐 CPU 的 42070、42071 对照。三种子矩阵中，CUDA 在 2/3 个 seed 上
  累计回报更高，CPU 在 seed 42071 上反而更高；但轮末固定起点达到 64/64
  的是 CUDA **3/3**、CPU **1/3**。因此设备造成的轨迹差异跨 seed 存在，
  CUDA 的最终成功率更稳定，但不能表述为每个 seed 都普遍更优。详见
  [三种子 CPU/CUDA 矩阵报告](loro_mountaincar/results/device_control_cpu_seeds/comparison/REPORT.zh-CN.md)。
- 同一 GPU 42069 权重完成 author/legacy 评估协议交叉：author 完整累计
  回报 **-889114.0**、轮末固定起点 **64/64**；legacy 为 **-1197938.0**
  和 **0/64**，仅出现 4 个改善点。确认评估器会改变后续在线学习轨迹。详见
  [评估协议交叉报告](loro_mountaincar/results/comparisons/evaluator_cross_42069/REPORT.zh-CN.md)。
- 已完成外部 `.d3` 权重 300 点入口和统一汇总器：验证权重哈希、超参数一致、
  共享/独立 seed 语义、恢复等价性和 300 点结构，并区分共享五轮与独立权重单位。
- Figure 3 的 seed 42069 初筛已完成。LORO 重新加载权重均值为 -59555.6，
  LORO-mix 为 -60000.0，on-policy 为 -59951.8；两项核心比较都只有
  2/5 轮方向一致，未通过 3/5 晋级门槛。因此 300 点预算下没有稳健的
  “预训练必要性”信号，不进入长训练。详见
  [Figure 3 报告](loro_mountaincar/results/comparisons/figure3_seed42069/REPORT.zh-CN.md)。
- Figure 4 数据质量初筛已完成：LLM、random、on-policy 数据预训练均值分别为
  -59730.2、-59828.0、-59997.8。LLM 预训练最高，但相对两个对照组均只有
  1/5 轮为正，未通过 3/5 门槛，因此不宣称高质量数据带来稳定收益。详见
  [Figure 4 修正报告](loro_mountaincar/results/comparisons/figure4_seed42069_poststep/REPORT.zh-CN.md)。
- Protocol v1.1 的三种子 ×6000 点长预算实验已完成。LLM、random、on-policy
  数据预训练累计回报均值分别为 **-1071104**、**-989124**、**-1085953**；
  轮末固定起点成功数分别为 **64/192、128/192、64/192**。LLM 只在 1/3 个
  seed 上优于 random 数据，当前实现未复现“LLM 数据质量更优”。详见
  [6000 点三种子矩阵报告](loro_mountaincar/results/comparisons/long_budget_6000_seed_matrix_poststep/REPORT.zh-CN.md)。
- 进一步补充样本效率分析：LLM、random、on-policy 达到连续 10 块均值 -170
  的 seed 数分别为 1/3、2/3、1/3；平均学习曲线面积分别为 128896、210876、
  114047。只有 LLM seed 42071 的单条成功轨迹面积最高，但跨 seed 没有一致
  的“更快接近解”优势。详见
  [样本效率报告](loro_mountaincar/results/comparisons/long_budget_6000_sample_efficiency_poststep/REPORT.zh-CN.md)。
- Protocol v2.0 的 seed 42069 GPU-only 6000 点重跑已完成。LLM、random、
  on-policy 数据预训练的轮末固定起点为 **64/64、64/64、0/64**；on-policy
  基线为 56/64，LORO-mix 为 0/64。random 在第 331 块首次改善，LLM 在第
  1115 块，LLM 的单位置学习面积仍低于 random。详见
  [GPU-only 6000 点报告](loro_mountaincar/results/comparisons/gpu_ablation_6000_seed42069/REPORT.zh-CN.md)。
- GPU-only 五 seed 比较已完成：LLM/random 最终成功率均为 320/320，但累计
  回报均值为 **-905779.2 vs -830441.8**，学习曲线面积为
  **292221 vs 367558**。random 在 5/5 个 seed 上优于 LLM；达到 -170
  的时间在 4/5 个 seed 上更快。详见
  [GPU 五 seed 报告](loro_mountaincar/results/comparisons/gpu_llm_vs_random_5seed/REPORT.zh-CN.md)。
  [归档核对](loro_mountaincar/results/step5_gpu251/analysis/legacy/budgets.csv)更正旧报告的离线预算为 3,000 步。6,000 是曲线点数。旧 LLM 的五条曲线与后续 `author_shift` 组逐点相同。
- 已完成 transition 时序审计与控制实验：LLM/random 各 2000 条 transition
  的 `standard` 与 `author_shift` 数据只在 observation 时序上不同，
  环境重放、动作、奖励、边界和统一预训练 RNG 检查全部通过。seed 42069 的
  GPU 6000 点 A/B 中，LLM-standard/LLM-author-shift 累计回报分别为
  **-846341 / -943316**，两种 random 条件均为 **-1198000**；两种表示下
  LLM 都优于 random。完整五 seed 矩阵进一步显示明显的 seed × transition
  交互：LLM-standard 为 **-1042952 ± 173463**、LLM-author-shift 为
  **-905779 ± 37704**、Random-standard 为 **-1098788 ± 221744**、
  Random-author-shift 为 **-1019779 ± 193504**；LLM 在 standard 下
  4/5 胜过 random，在 author-shift 下仅 3/5，未达到 4/5 稳健性门槛。
  `standard` 保留为语义正确的分析格式，`author-shift` 保留为作者源码
  复现格式，不能声称某一种格式普遍更快。详见
  [transition A/B 报告](loro_mountaincar/results/comparisons/transition_ablation_6000_controlled_seed42069/REPORT.zh-CN.md)
  、[完整五 seed 报告](loro_mountaincar/results/comparisons/transition_matrix_5seed/REPORT.zh-CN.md)
  和 [transition format 审计](loro_mountaincar/results/audits/transition_formats_controlled_seed_2026-12-04.json)。
- 五轮共享模型并非五个独立种子。300 点论文窗口与 5990 点缓存长轨迹的
  区别已于 2026-12-08 审计确认，见
  [协议确认文档](docs/协议确认-300与5990.md)。

## 安装与运行

后续默认使用 Torch 2.5.1+cu121 的旧 GPU 环境。本机在仓库根目录执行以下命令即可复用已验证的环境。预训练归档使用单线程，下面的 16 线程设置与旧版全 GPU 在线基准一致。

```powershell
conda activate wsy
cd loro_mountaincar
$env:PYTHONPATH = (Resolve-Path .runs/gpu_deps).Path
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'

# 快速验证；输出目录必须为空或不存在
python train.py --smoke --output-dir outputs_smoke_author

# 本地标准实验：作者格式、建好数据集后设 seed、GPU 预训练和在线训练一段
python run_gpu_ablation.py --method llm-author-shift --seed 42069 --blocks 5990 --output-dir results/standard_gpu251_seed42069

# 中断后使用相同参数，增加 --resume
python run_gpu_ablation.py --method llm-author-shift --seed 42069 --blocks 5990 --output-dir results/standard_gpu251_seed42069 --resume
```

新机器可从仓库根目录执行 `conda env create -f loro_mountaincar/environment.yml`，再激活 `loro-mountaincar-gpu251`。该安装方式直接安装 GPU 依赖，`.runs/gpu_deps` 仅用于本机已有的 `wsy` 环境。
作者缓存已随项目提供，以上训练不需要重新调用 Qwen。

## 目录与证据

| 路径 | 内容 |
|---|---|
| [中文运行说明](loro_mountaincar/README.zh-CN.md) | 两种协议、恢复方式、实验计划 |
| [协议确认：300 与 5990](docs/协议确认-300与5990.md) | 论文 Figure 2、作者缓存与命令行口径的权威说明 |
| [作者原始流程与复现边界](docs/作者原始流程与复现边界.md) | 作者代码流程、已有复现层级和尚未完成的严格复现 |
| [本地旧版实验报告](loro_mountaincar/results/author_sequential_3000_cpu/REPORT.zh-CN.md) | -46363.4 的数据与限制 |
| [新旧版分差的对照实验](loro_mountaincar/results/protocol_ablation/REPORT.zh-CN.md) | 在线设种子、评估环境和随机抽取的分项对照，含固定起点复测 |
| [作者预训练长训练报告](loro_mountaincar/results/author_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md) | 作者权重五轮 5990 块结果：-48762.0 |
| [GPU 预训练长训练报告](loro_mountaincar/results/gpu_pretrain_7b_3000_5990_cpu/REPORT.zh-CN.md) | GPU 重训后五轮 5990 块结果：-43688.4 |
| [旧版代码快照](loro_mountaincar/baselines/20261112_legacy/) | 产生上述结果时的原始训练实现 |
| [实现核对记录](loro_mountaincar/IMPLEMENTATION_NOTES.md) | 论文与源码差异、尚未对齐事项 |
| [新版验证记录](docs/新版训练流程验证.md) | 本次修改、测试结果及后续实验 |
| [后续实验计划](docs/后续实验计划.md) | 逐项完成情况、待补消融、Protocol v2.1 和历史进展 |
| [零基础讲义](docs/零基础讲义.md) | 课程学习材料 |

原论文 PDF 位于仓库根目录。作者实现与数据来源：
[LORO-legacy](https://github.com/duongnhatthang/LORO-legacy)。
