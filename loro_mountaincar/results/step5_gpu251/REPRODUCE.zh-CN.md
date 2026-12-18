# 如何复核步骤 5、6、7

原始路径均相对于项目的 `loro_mountaincar`。这里区分数据重算、策略推理和真正训练。查阅已生成的 CSV、图和报告无需任何 Python 环境。模型、完整恢复点和工作日志留在原计算机上，受 Git 忽略规则保护。不要对不可信的模型或检查点使用本项目的本地加载器。

只想看进度时用 `python verify_step567.py --progress`，它只读取记录，不加载神经网络。完成后用 `python verify_step567.py` 检查运行配置、逐点计分、源码、分析结果和清单。使用 `--deep` 还会在本地逐个计算 3,741 份在线快照、恢复点、步骤 4 的末模型和复用边界及矩阵离线权重的 SHA-256。核对脚本仅依赖 Python 3.10 及以上标准库。

最终清单在步骤 7 目录。`inventory.csv` 逐个列出运行、上游记录与哈希。`offline_models.csv` 对应预训练快照。`model_snapshots.csv` 列出每个运行按计划保存的全部在线权重文件，含起始与中间时间点。`analysis_files.csv` 记录分析输入的 CSV、JSON、NPZ、图和相关源码。`inventory.json` 保存各表及核对脚本的哈希。首次生成清单用 `--deep --write`。该命令会替换本次五份清单，普通复核无需加 `--write`。

核对脚本对 478 个新运行目录逐项确定预期组别和长度。边界分叉只计增量，已复用的步骤 4 第一段及步骤 5、6 之间的重复窗口不再计数。各组共 302,070 个主训练块，先在线再预训练组另有 250 个引导块。根据实际检查点计数，空池开始的连续 N 块共更新 200N − 258 次，有足量预填充时为 200N 次。检查器同时核对这一差异和段间更新计数。离线清单覆盖步骤 6、7 合集中的 40 个条件与种子快照，含 15 个原有快照。1,000 和 3,000 步可能来自同一次训练。

## 旧环境

从项目目录进入 `loro_mountaincar`，在同一 PowerShell 会话设置以下变量。

```powershell
$env:PYTHONPATH = (Resolve-Path .runs/gpu_deps).Path
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
$env:PYTHONIOENCODING = 'utf-8'
# 请先激活实验环境
$py = 'python'
```

环境检查要求 RTX 4090、CUDA 设备 0、Torch 2.5.1+cu121、Gymnasium 0.29.1、NumPy 2.2.6、d3rlpy 2.6.1 和 16 个 Torch 线程。Gym 环境、统计量和线性回归用 CPU。DDQN 训练、固定起点与隐藏层推理均在 GPU。评估采用作者协议，每个在线训练块由 200 个环境步和一次在同一环境的贪心评估构成。每个训练块不一定等于一局。

## 先核对归档

- [步骤 4 清单](../comparisons/step4_gpu251_5seed/sources.json)记录各组的来源、配置与哈希。恢复点含在线网络、目标网络、Adam、更新计数、两个环境、回放池和随机状态。不要用同名但不同环境的旧权重替换。d3rlpy 的单独 `.d3` 不含外层更新计数，重载离线状态时按 Adam 步数恢复。
- [作者缓存来源](author_audit/sources.json)与[模型规模和局数来源](../step6_gpu251/author_audit/sources.json)提供固定提交、文件名和哈希。原 7B 与 10 局缓存位于 `data`。作者在线脚本在 `.runs/author_repo_audit/online_main.py`。辅助缓存、辅助脚本与 notebook 在 `.runs/step5`，32B 与 20/30 局缓存位于 `.runs/step6`，这两处均在原文件名后增加 `.source`。下载件仅作数据和源码核对，不执行其中的代码。
- 已核对 7B 与 32B 的 [NPZ 文件](../step6_gpu251/author_audit)只含数值数组，可用 `np.load(..., allow_pickle=False)` 查看，含动作前、动作后两套观测以及动作、奖励和建库用的局尾标志。32B 的局尾来自记录结束，不能据此认定到顶。
- 训练日志目录 `.runs/gpu_resumable/<原组名>/d3rlpy_logs` 中每 200 步的离线快照由 [模型清单](features/core/models.csv)逐一引用。相同日志只选一个。通过第 3,000 步快照与步骤 4 起始模型文件哈希和中间快照一致性核验。
- 12 月 3 日历史 GPU 报告的离线预算有误。[更正明细](analysis/legacy/budgets.csv)将十份配置、九份起始和十份末尾模型的 Adam 步数同原始曲线、历史汇总和步骤 4 对齐。随机 42069 缺起始模型。`dec04_` 列只对照当时覆盖的 42069，其他种子留空。下方 `--audit-budgets` 只写更正明细，保留历史报告原件。

## 不训练的复核

重算脚本只读取原训练目录，会重新生成本次相应分析文件。优先阅读已有结果。步骤 5 作者原图检查保留原目录，重算请指定一个新的空目录。

```powershell
& $py compare_gpu_llm_random_seeds.py --audit-budgets
& $py audit_step5_cache.py --output-dir .runs/step5/audit-check
& $py audit_step6_cache.py
& $py audit_step5_fresh.py
& $py replot_loro_mountaincar.py
& $py step5_learning_speed.py --interval
& $py analyze_step5_boundaries.py --full
& $py analyze_step5_features.py core
& $py check_step5_probe_sensitivity.py
& $py check_step5_standard.py
& $py audit_step5_swaps.py
& $py audit_step5_replay.py
& $py analyze_step5_features.py early
& $py analyze_step5_short.py --extra
& $py analyze_step5_controls.py interval
& $py analyze_step5_controls.py all
& $py analyze_step5_mix_sources.py
& $py run_step5_actions.py audit
& $py analyze_step5_mix_sources.py --actions
& $py probe_step5_transfer.py
& $py probe_step5_mix.py
& $py audit_step5_fifo.py
& $py analyze_step5_values.py archive
& $py analyze_step5_values.py short
& $py analyze_step5_values.py later
& $py analyze_step5_values.py controls
& $py track_step5_q.py short
& $py track_step5_q.py controls
& $py analyze_step6.py offline
& $py analyze_step6.py online
& $py analyze_step7.py --reused-only
& $py analyze_step7.py
& $py probe_step7.py offline
& $py probe_step7.py online
& $py plot_step5.py
& $py plot_step56_results.py all
& $py plot_step7.py
& $py verify_step567.py --deep
```

完整验证需对应训练任务已结束。只检查首批 110 个窗口时，运行短程汇总不加 `--extra`。固定起点评估使用 100000–100063 的环境种子，同一末模型的评估以权重和评估脚本哈希缓存。上面有些脚本重做推理，不会调用 DDQN 更新。可用下列命令仅核对第一批长历史配对，或在不改变训练状态的前提下检查试跑过的五个控制组。

```powershell
& $py analyze_step5_boundaries.py
& $py analyze_step5_controls.py pilot
```

打印版使用 [build_mountaincar_report.py](../../build_mountaincar_report.py) 从 CSV 与最终清单排版。用装有 ReportLab 的 Python 运行该脚本，读取 Windows 微软雅黑常规和粗体字库，写入项目的 `output/pdf`。排版不加载深度学习框架，不需要变更上述旧环境。

## 检验分析代码

在上述旧环境中执行以下命令。原计算机从 Anaconda 基础环境引入 pytest，项目依赖优先采用 wsy 和 `.runs/gpu_deps`。测试用独立临时目录，运行时警告按错误处理。2026 年 12 月 14 日最后一次执行共 56 项通过，涵盖两种旧曲线编号、达标与未达标的分组、回放池边界、数据分割及快照数量。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $py -c "import sys,uuid;import pytest;sys.exit(pytest.main(['-q','tests','-W','error::RuntimeWarning','--basetemp=.runs/test_step4_'+uuid.uuid4().hex]))"
```

## 仅供恢复未完成的训练

完整训练耗时较长。下列各队列只在确有缺项时使用。训练程序核查运行器、依赖、模型来源及配置，自动跳过已完整结束的目标，从现有检查点恢复暂停项。不要并发运行写入相同目录的两份队列。旧版训练组始终只读。

| 阶段 | 入口 | 依赖 |
|---|---|---|
| 42069 的第 2–5 个长段 | `launch_step5.py long --workers 3` | 步骤 4 三种预训练组的第 1 段恢复点 |
| 五种子配对窗口 | `launch_step5.py windows --workers 3` | 步骤 4 的 15 个第 1 段末恢复点，42069 继承支直接复用长段 |
| 五次短训练和第 2 轮重载 | `queue_step5_controls.py short --workers 3` | 15 个离线结束权重，另含 4 个逐轮新建模型的基准 |
| 步数及数据量消融权重 | `prepare_step6.py` | 已校验的 NPZ 和 7B 第 1,000 与 3,000 步的归档 |
| 目标网络间隔与冻结组 | `queue_step56.py a --workers 3` | 步骤 4 和空出的三个进程位置 |
| 后续长段配对、微调、短程矩阵 | `queue_step56.py b --workers 3` | 前四段长程主线完成，步骤 6 权重齐备，步骤 5 短程 LLM 首轮已初始化 |
| 另四个种子的新建模型组 | `queue_step56.py extra --workers 3` | 与首个种子的短程补充对照合并统计 |
| 相同预填充量的数据来源对照 | `run_step5_mix_sources.py batch --workers 1` | 复用 mix 间隔 200 起始状态与第 4 步数据，每组 1,000 块 |
| 示范动作顺序对照 | `run_step5_actions.py batch --workers 2` | 仅新增局内置乱与始终向右。原始十局起点不变，每组 1,000 块 |
| 步骤 7 入选条件快照 | `prepare_step7.py` | 复用十局归档与步骤 6 首个种子，二十局新增数据每个种子只拟合一次 |
| 步骤 7 同配置逐种子确认 | `run_step7_confirmation.py batch --workers 3` | 复用 40 个窗口，补充 22 组各五轮，组间输出独立 |

训练中的 `progress.json` 只记录最近一次写盘状态。完整性由 `status=complete`、目标长度、逐点回报、曲线、模型和检查点哈希共同判定。需要停止时应以最后一个完整检查点为恢复依据。训练程序中途改动会使哈希失配，不能通过手改指纹强行接续。
