# 复核 Adam 消融、实际爬坡轨迹及最终汇总

从项目的 `loro_mountaincar` 目录运行。只核对结果时无需启动训练或调用大模型。实验设计见[单因素对照](design.zh-CN.md)，额外的反向速度查询见[补充检查](direction.zh-CN.md)。公开缓存、原运行、教师与目标的对应关系见[上阶段说明](../REPRODUCE.zh-CN.md)。

使用 GitHub 下载的文件独立核对最终结果时，请直接阅读第 6 节。前面涉及模型文件的命令需要本地训练存档。

## 1　旧环境

沿用 NVIDIA RTX 4090、Torch 2.5.1+cu121、d3rlpy 2.6.1、Gymnasium 0.29.1、NumPy 2.2.6 和原来的 16 线程设置。离线模型加载、在线训练和策略推理使用原 GPU 环境。汇总、物理检查和图表制作在 CPU 完成。模型和断点只从本项目可信存档加载。

```powershell
# 请先激活实验环境
$py = 'python'
$env:PYTHONPATH = (Resolve-Path .runs/gpu_deps).Path
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONFAULTHANDLER = '1'
```

## 2　只读复核

下列命令不会重新训练。重放记录和方向查询均从已保存的文件读出。缺失文件或哈希变化会停止核对。逐条检查模型、曲线和重放需要一些时间。回放页的全轨迹校验另需 Node.js，使用本地内置模块。

```powershell
& $py -B replay_mechanism.py keep head reset --verify
& $py -B summarize_mechanism.py --verify
& $py -B probe_policy_direction.py --verify
& $py -B check_adam_starts.py --verify
& $py -B make_mechanism_inventory.py --verify
& $py -B make_motion_player.py --verify
& $py -B write_mechanism_reports.py --verify
& $py -B tests/test_mechanism.py -v
```

旧实验的 17 项测试可分别运行以下命令。本轮额外 14 项覆盖方向定义、初始状态、物理转移、早停、动作填充、真实到顶标记、种子单位、配对差值、示范前缀、原始快照与去重。表格写入测试只在工作区临时目录中执行。

```powershell
& $py -B tests/test_improvement_losses.py -v
& $py -B tests/test_score_experiments.py -v
& $py -B tests/test_archive_controls.py -v
& $py -B tests/test_improvement_tables.py -v
```

## 3　工作流与恢复

只在有缺失运行或主动恢复训练时使用本节。所有父模型取原来在线第 0 块存档，哈希必须与既有预训练输出相同。未调用任何模型生成示范，未启动新一轮离线预训练。新运行写到 `results/improvements/mechanism/reset`。每个运行只允许一个进程写入，不要在队列已运行时重复启动。

```powershell
& $py -B -u launch_adam.py --workers 2
```

- `first` 和 `matched` 分别是作者 32B、作者 7B 与相同首批种子。 `confirm` 为 32B 的第二批。可用 `--batch first`、`--batch matched` 或 `--batch confirm` 限定。默认顺序覆盖三批共 45 条，跳过核验成功的已完成曲线。
- 每条曲线保留原来 3,000 次更新后的参数和 DDQN 更新时钟。清空 Adam 后六组参数的旧一阶矩、二阶矩及其步数均移除。第 1 块无更新。第 b 块结束时新增的更新数为 max(0, 200b − 258)。第 270 块完成 53,742 次在线更新，DDQN 总计数为 56,742。全程原始环境每步 -1。
- 初次核对中，32B 行为克隆 42069 有意在第 2 块暂停，从同一断点续至第 270 块。运行恢复时会检查代码和设计哈希、参数时钟、空池起点、初始随机状态与快照。运行中不编辑已登记的代码或设计文件。
- 日志在 `.runs/improvements/optimizer`。训练器按预定时点、首次离开回报下限、首次十块达标、每 25 块等时机保存状态。进程异常退出时，队列对没有 Python 异常栈的原生退出最多续跑一次，异常信息另存 `*_exit.json`。完成的曲线只读验证。

已有权重齐全时，以下命令按顺序重建并核对轨迹和分析。已有重放和动作查询先检查哈希，缺失时才做新推理。在线训练过程中如需分批重放，只在对应继承组的第 0 块记录已经生成后运行 `replay_mechanism.py reset --ready`。

```powershell
& $py -B -u replay_mechanism.py keep head
& $py -B -u replay_mechanism.py reset
& $py -B -u summarize_mechanism.py
& $py -B -u probe_policy_direction.py
& $py -B -u check_adam_starts.py
& $py -B make_mechanism_inventory.py
& $py -B plot_mechanism.py
& $py -B make_motion_player.py
```

打印版使用 ReportLab 和系统微软雅黑，借用旧报告的排版函数，不会覆盖旧报告。下面使用项目所在 Windows 机器上随 Codex 提供的 Python，主实验环境保持不变。也可直接用装有 ReportLab 的其他 Python 解释器。最终两份 Markdown 在 PDF、回放和索引生成后写入。

```powershell
$deps = Split-Path (Split-Path (Split-Path (Get-Command node).Source -Parent) -Parent) -Parent
$docpy = Join-Path $deps 'python/python.exe'
& $docpy -B build_mechanism_report.py
& $py -B write_mechanism_reports.py
```

## 4　怎样核对单个结论

| 问题 | 直接证据 |
|---|---|
| 前 50 块重置相对继承的差值 | [配对均差](online/effects.csv) 中筛选 batch 为 all，variant 为 reset，control 为 keep，arm 为 RBC，metric 为 first50 |
| 每个模型何时首次达标 | [逐种子指标](online/by_seed.csv) 的 rolling170 是首个完整十块窗口的末块。first 单独记录首次回报高于 -200，空白表示观察期内没有出现 |
| 模仿目标在 7B 与 32B 上的增益差 | [同种子增益](online/interaction_by_seed.csv) 与[五对合计](online/interaction.csv)，同一教师内先做增益差，再以 32B 减 7B |
| 只换 Adam 是否改变了起点 | [运行成本与起点](online/costs.csv)、[继承与换头核对](online/head_audit.csv)，以及每个重置目录的 provenance.json。网络逐张量校验，文件哈希会因优化器变化而不同 |
| 第 5 块究竟多少局出现双向推力 | [按组动力学](fixed/groups.csv) 中筛选 kind 为 keep、arm 为 RBC、block 为 5。batch 为 first 是 320 局，为 all 是 640 局 |
| 第 10 到 50 块哪些成功丢失 | [配对成败](fixed/transitions_by_seed.csv) 中的 kept_goal、lost_goal、gained_goal、never_goal。最后一项只表示这两个时点均未到顶 |
| 如何重放某一局 | 在[回放页](../../../../docs/MountainCar轨迹回放.html)选训练种子、固定起点和模型阶段，或直接载入 [RBC 42069 的第 10 块](tracks/keep/RBC_42069/b10.npz) |
| 哪些曲线是真正新增的 | [总清单](inventory/runs.csv) 的 source 为 reset，共 45 条。reused_previous_run 表示在整个改进阶段开始前已经存在的完整在线运行 |
| 是否把不同类型的起点当作独立样本 | [逐种子结果](fixed/by_seed.csv) 先按同一模型聚合 64 个固定起点，再按训练种子平均 |

R、RD、RBC 依次对应作者 32B 的原版、动作监督和行为克隆。M7、M7D、M7BC 对应作者 7B 的同三种目标。keep 保留完整状态，reset 只移除 Adam 历史，head 是原先的换头组合。旧实验的本地 7B 组 A、D、BC 与作者等长 7B 组分开。

[额外起点复测](starts320.zh-CN.md)单列。第二批的五对 32B 行为克隆在旧起点之外的 320 个起点再作检查，复用旧组记录，另行校验 4,800 局。

## 5　重放格式与独立校验

- [重放目录](tracks/) 按处理方式、方法种子和训练块分层。每个 NPZ 含 starts、states、actions、steps、success。状态数组是 64 × 201 × 2，位置在前、速度在后。动作是 64 × 200，0 左推、1 滑行、2 右推。有效终止状态保留，之后的状态和动作分别填 NaN 与 -1。第 0 块的重置组复用继承组数据，模型一致性检查另行执行。
- [数值核验清单](audit.json) 记录每个模型对应的源曲线和文件哈希。独立动力学校验从种子 100000 至 100063 重构初始位置，按原环境的双精度内部动力学更新和左边界速度归零规则重算整局，与记录的每一步单精度观测严格比较。终止与超时分开检查。
- [速度方向查询](direction/predictions.npz) 中 actions 的维度依次为 911 个模型时点、2 个方向、5,028 个状态。负速度在前、正速度在后。通过 [array_row](direction/by_seed.csv) 的零基下标取对应模型。该项使用批量查询，真实到顶率来自单状态逐步决策。两类结果用途不同。
- 方向和能量指标均取前 100 步，若在此前已到顶，则在终止时截止。推力换向略过滑行，速度换向略过零速度。方向是否一致以动作前的运动方向为准。逐局表的 first_both_step 是第一次两种推力都已经用过的步数，采用从 1 开始的编号，0 表示直到整局结束也未出现两种推力。具体公式和限制见[数值附录](REPORT.zh-CN.md)。

### 网页跨语言精度

网页优先使用原始双精度起点和动作序列重建逐步观测。导出器会和 Gymnasium 记录的单精度数组逐值比较。若出现一个可表示浮点间距以内的舍入差异，整局直接嵌入原始状态。更大的偏差或终止不匹配会中止导出，不放宽最终哈希检验。

本次只有清空 Adam 的 R 组模型 42070、第 270 块、起点 100013 的第 171 步速度相差一个浮点间距，约 9.1 × 10⁻¹³。使用该局的原始数组后，Node.js 和浏览器按相同顺序读取的 10,835,459 个位置速度对均与原始观测的 SHA-256 完全一致。该处理仅用于回放展示，不影响训练或任何统计值。

## 6　独立复核交付文件

在上面的打印版环境中用带有 pypdf 的 Python 执行。它直接重读 280 条源曲线，独立重算达标、主要效应、配对差和逐一剔除范围，检查 61,184 条含共用起点的逐局记录与回放数据是否一致，并核对 PDF、文档链接和[交付清单](release.json)。默认只读。作者重新排版并完成复查后可用 `--record` 更新校验清单。

```powershell
& $docpy -B verify_mechanism_release.py
```

若本机已提供 Playwright 和 Chromium、Chrome 或 Edge，还可测试回放页的按钮、进度条、窄屏布局和全部 956 种选择组合。在本项目的桌面环境使用随附的 Node.js 依赖。此项浏览器检查只读取本地文件，不访问外部网站。

```powershell
$env:NODE_PATH = Join-Path $deps 'node/node_modules'
node tests/test_motion_browser.cjs
```
