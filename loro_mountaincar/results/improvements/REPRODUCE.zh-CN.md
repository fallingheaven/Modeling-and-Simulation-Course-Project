# MountainCar 改进实验复核与续跑

**2026 年 12 月 18 日更新。** 14B 只完成过原版 DDQN 的单因素检验，现已结束该方向。其[五条历史结果](../teacher14/REPORT.zh-CN.md)保留在原始清单和校验文件中。以下命令按原始清单复核，涉及 C14 的步骤只读旧数据。当前报告、对照表与本地 7B 图不再纳入 C14，配对统计也排除任何一侧为 C14 的组合。

原清单 235 条含 C14 五条，另有双阶段评分五条，归档共 240 条。当前范围取原清单的 230 条加双阶段评分五条，共 235 条。分析脚本仍校验完整归档，使用原始 CSV 时请按此范围筛选。

从 `loro_mountaincar` 目录运行。优先阅读[报告](REPORT.zh-CN.md)和[实验设计](design.zh-CN.md)。脚本依赖原项目的本地数据、权重、断点、缓存和固定版本环境，只有汇总表时不能从零重建训练。请保留原目录结构，避免向旧实验目录写入。

## 1　只读复核

使用旧环境的 PowerShell 配置。GPU 编号 0，RTX 4090，Torch 2.5.1+cu121，d3rlpy 2.6.1，Gymnasium 0.29.1，NumPy 2.2.6。模拟环境与回归在 CPU，DDQN 训练和预测在 GPU。首次创建旧环境和对应数据的步骤见[原 GPU 实验](../step5_gpu251/REPRODUCE.zh-CN.md)、[原提示与蓄力提示](../prompt_ab/REPRODUCE.zh-CN.md)和[14B](../teacher14/REPRODUCE.zh-CN.md)。

```powershell
# 请先激活实验环境
$py = 'python'
$rl = (Resolve-Path .runs/gpu_deps).Path
$env:PYTHONPATH = $rl
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
$env:PYTHONIOENCODING = 'utf-8'

& $py -B status_improvements.py --detail
& $py -B verify_improvements.py --partial --deep
```

上面两项只需要标准库，可在运行中查看。前者只统计清单及已落盘的进度，不保证对应进程仍然存活。后者对完成的运行独立读取曲线、元数据、模型及评测，并重算数值。训练中的模型定期发布进度，日志可能比进度文件更靠前。所有批次结束后再执行完整验证。

```powershell
& $py -B verify_prompt_pair.py --deep
& $py -B verify_teacher14.py --deep
& $py -B verify_improvements.py --deep
& $py -B check_32b_starts.py --verify
& $py -B check_improvement_values.py --verify
& $py -B compare_interaction_budgets.py --verify
& $py -B diagnose_score_drift.py --verify
& $py -B score_stopping.py --verify
& $py -B evaluate_continuity.py --verify
& $py -B diagnose_continuity.py --verify
& $py -B tests/test_improvement_losses.py -v
& $py -B tests/test_score_experiments.py -v
& $py -B tests/test_archive_controls.py -v
& $py -B tests/test_improvement_tables.py -v
& $py -B write_improvement_tables.py --verify
```

测试覆盖模仿损失和梯度、提示组、Jev 离线解析与公开分值、原生奖励隔离、等长裁剪、配对起点、留出边界和所有写入目录的唯一性。只对可信本地断点运行模型加载脚本。核对归档可先用标准库验证哈希。

## 2　示范及公开评分表

A、B、C14 来自早期正式实验。作者 7B、32B 采用步骤 6 已校验的数值转移。F 直接从 A 挑选，T、JSon 使用已训练好的 A。P、Z 只在本地采用同一个 8 位 7B 和推理依赖。下面的 `--verify` 只从已保存的分批输出和输入 ID 重建示范，不生成新回答。首次补采缺失批次时去掉 `--verify`，已有批次依照输入与种子核验后跳过。

```powershell
$env:PYTHONPATH = (Resolve-Path .runs/teacher_deps).Path + ';' + $rl
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HOME = Join-Path (Get-Location) '.runs/teacher_hf'
& $py -B collect_improvements.py P Z --verify
$env:PYTHONPATH = $rl
& $py -B mountaincar_jev_score.py
& $py -B summarize_teachers.py
```

`mountaincar_jev_score.py` 从[已固定的 50 项评分](jev_score/mountaincar.json)和[公开许可](jev_score/LICENSE.txt)重放仿真，不访问外网。逐动作试算输出在 [decisions.csv](jev_score/decisions.csv)，判分条件见[补充实验](followups.zh-CN.md)。Jev Choice 的请求预览另见[Jev 使用说明](Jev使用说明.md)，本清单不发起付费请求。

## 3　恢复训练

先查看 `.runs/improvements/*queue*.log` 和已有进程。每一组的每一个种子只允许一个进程写入。以下是按依赖顺序整理的串行命令清单，单条命令中的工作进程数可按机器负载减少。成功完成的条件核验后跳过。已暂停的条件从最近的完整断点恢复，包含网络、优化器、环境、回放池及随机状态。不要删除进度文件或绕过来源检查。新训练代码、种子或环境与归档不匹配时应先核实差异。

```powershell
& $py -B launch_improvements.py D BC R RD RBC F S T --workers 2
& $py -B launch_improvements.py P Z --workers 2
& $py -B launch_followups.py Dperm BCperm JSon JSdemo JSoff JSeq --workers 1
& $py -B launch_followups.py JSD JSBC Rperm Raw HeadA HeadD HeadBC --workers 2
& $py -B launch_followups.py A D BC Dperm BCperm --new --workers 2
& $py -B launch_archive32.py R RD RBC RBCperm --workers 1
& $py -B launch_archive32.py M7 M7D M7BC Rstd RDstd RBCstd --workers 2
& $py -B launch_archive32.py R10 R10D R10BC HeadR HeadRD HeadRBC --workers 2
```

`--new` 只给 7B 的五项复核使用。32B 的三项复核在 `launch_archive32.py` 中按组自动选择新种子。A、B、C14 共 15 条、R 及 R10 各一条完整归档直接复用。全部登记 235 个“条件 × 训练种子”，其中 218 条新在线曲线。该数字包括额外机制检验，不能当作 235 个独立重复。标记 `paused` 的短程自检保留进度，恢复后仍只算一条。A 和 D 未同时触底，无需追加 1,000 块。

**另外五条曲线。** 在上述清单后追加了 JSboth 独立对照。使用 JSoff 的同一份离线模型继续训练，并保留在线公开评分。仅在 JSoff 和 JSon 已经完成时使用。不改变原 235 条的归档计数。两组之间没有重复预训练。结果与额外成本单列在 `jev_score/continuity`。第 3 块暂停后已验证能够恢复到第 5 块，后续仍使用同一断点。

```powershell
& $py -B train_continuity.py
```

## 4　逐模型评测与汇总

以下操作不更新 DDQN。先按模型哈希核对已缓存的复测。预设评测在离线结束、第 1、10、50、100、200 和末块。首个高于 −200 和十块均值达到 −170 的额外时点按表现选出，单独标记。旧实验没有留存该时点时留空。`--more` 读出额外 6 个快照。普通评测命令可用 `--ready` 处理先完成的条件，32B 单独的入口使用 `--partial`。汇总脚本允许 `--partial` 时只用于中途查看。

```powershell
& $py -B evaluate_improvements.py A B C14 F S T Z P R
& $py -B evaluate_improvements.py D BC RD RBC --more
& $py -B evaluate_followups.py Dperm BCperm Rperm JSdemo JSeq JSon Raw HeadA HeadD HeadBC
& $py -B evaluate_followups.py JSoff JSD JSBC --more
& $py -B evaluate_followups.py A D BC Dperm BCperm --new
& $py -B evaluate_archive32.py
& $py -B check_32b_starts.py
& $py -B check_improvement_values.py
& $py -B compare_interaction_budgets.py
& $py -B diagnose_score_drift.py
& $py -B score_stopping.py
& $py -B evaluate_continuity.py
& $py -B diagnose_continuity.py
& $py -B summarize_improvements.py
& $py -B compare_improvements.py
& $py -B account_improvements.py
& $py -B probe_improvements.py
& $py -B plot_improvements.py
& $py -B write_improvement_tables.py
& $py -B verify_improvements.py --deep
```

主表在 `analysis`，包含 155 条。32B 的 80 条额外验证在 `archive32/analysis`。跨库配对见 `comparison`。两组记录以组名和种子联合索引，`initial` 为 42069–42073，`confirm` 为 42074–42078，`combined` 只对两批齐全的组给出。起点复查在 `archive32/starts320`。成本明细在 `costs`。时间按运行记录，包括读写和同时使用 GPU 的影响，离线耗时已在对应运行时间内，不能相加为实际墙钟时间。

`features` 使用步骤 5 的 16,384 个状态。训练、验证、测试三个分区按完整轨迹划分，分别为 128、48、80 局。读出第二隐藏层表示，岭回归正则由验证集选择，测试集只作评分。目标包括滑动方向、机械能及按速度方向施力时的剩余到顶步数。未训练模型已可读出许多信息，实际迁移另看新的输出头实验。

[按训练环境步数对齐](archive32/budgets/groups.csv)额外选取已有的首批 Raw、R、RD、RBC 共 20 条在线曲线，核对每个种子的在线起始随机状态。按示范数加在线训练步数对齐至 5,000、8,000、13,000 和 57,000 步，报告此时最近十次在线评估均值，以及每个种子是否曾达到十块均值 −170。示范计入成本、不计入回报。从零组用到第 285 块，另三组用到第 270 块。该项不计在线评测、模型推理或 GPU 耗时，属于结果出来后的比较。

附加的[起点 Q 值核查](archive32/values/groups.csv)使用步骤 5 的 `analyze_step5_values.query`。对 32B 原版、加动作监督、行为克隆两批各五种子，以及改回动作前状态的首批五种子，在第 10、50、100、200、270 块复用既有 64 起点的真实用步。每个模型在 GPU 上逐个查询初始状态下贪心动作的 Q 值。对用步 T 取实际折扣回报 −(1−0.99ᵀ) / 0.01。共 225 个快照，14,400 个配对读数。奖励始终为原环境的 −1。超时按实际 200 步计，另列提前或恰好到顶的正预测数。该项是在看到后期输出变化后追加的诊断，不据此选模型。带 `--verify` 时核验原始模型和测试哈希，并从单条预测复算各表，不调用 GPU。

## 5　异常与恢复

HeadD 的 42069 进程在第 1 块发布后、第 2 块写出前退出。原工作进程日志在参数行中止，启动器只报告非零退出，具体原因不明。[当时的进度](interruptions/HeadD_42069_b1/progress.json)、[曲线](interruptions/HeadD_42069_b1/curve.csv)及[原始文件哈希](interruptions/HeadD_42069_b1/source.json)均已留存。该断点记录 0 次梯度更新。读取原断点从第 2 块接续，先到第 10 块，核对首块回报、起始权重与来源不变，更新计数为 1,742。其余命令仍沿用原设置，额外启用 Python 的异常跟踪。同期完成的 42070 已由启动器复用。

首块用时未落盘，`costs` 明细用 `untimed_initial_blocks` 单列。交互数和更新数仍包含完整曲线，耗时只合计有记录部分。异常前未保存的计算不计入曲线。

BC 的新种子 42078 第一次在离线配置输出后中止。目录中当时只有空的 `offline` 文件夹，没有离线权重、进度或在线断点。工作进程和队列日志仅保留在本机，仓库保存了[两份日志的哈希](interruptions/BC_42078_offline/source.json)。日志没有提供退出原因。再次运行 `launch_followups.py BC Dperm BCperm --new --workers 2` 时，启动器核验并复用了已完成的 42074–42077。42078 用原种子从头启动，完成 3,000 次离线更新和 290 个在线块，末次更新计数 60,742。成本表只计完整重启的这次运行。
