# 提示词对照的复核与断点恢复

[实验设计](design.zh-CN.md) · [完整推理配置与权重哈希](collection/protocol.json) · [旧环境说明](../step5_gpu251/REPRODUCE.zh-CN.md)

下列 PowerShell 命令均从仓库的 `loro_mountaincar` 目录执行。查看汇总表和图片无需模型。带有 `.d3`、`.pkl` 的恢复点与生成缓存保留在原机，只加载本项目自己保存并核对过的文件。`.runs` 下的依赖、推理缓存和模型权重不进入 Git。

**最快的复核方式**是用 `python -B verify_prompt_pair.py` 检查数值记录。这一步只需 Python 标准库，从原始回报重新算配对均值，核对种子、起点和计数，验证分析脚本及数据的文件摘要。原机可加 `--deep` 逐个校验推理缓存、训练日志和快照。采集中或训练中加 `--progress` 可只读查看断点。

## 1　核对采集

训练沿用 `wsy` 与 `.runs/gpu_deps`。只在运行 7B 或检查生成记录时，额外在本进程的搜索路径前加上 `.runs/teacher_deps`。该目录含 Transformers 4.51.3、bitsandbytes 0.45.5、Accelerate 1.6.0 等推理组件。没有升级旧训练环境。

```powershell
# 请先激活实验环境
$py = 'python'
$rl = (Resolve-Path .runs/gpu_deps).Path
$env:PYTHONPATH = (Resolve-Path .runs/teacher_deps).Path + ';' + $rl
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HOME = Join-Path (Get-Location) '.runs/teacher_hf'

& $py -B collect_prompt_pair.py --through 3 --verify
& $py -B probe_prompt_states.py --verify
& $py -B repeat_prompt_probe.py --verify
```

这些 `--verify` 命令只读现有生成记录。它们核对本地权重、推理配置、作者脚本和输入，重新解码生成缓存，逐项比较数字动作与记录。主采集还重放 Gymnasium 环境，验证起点、奖励、动作前后状态和两种结束标志。检查缺少缓存时会报错，不会请求新生成。

- `.runs/qwen25/verified` 使用 [Qwen2.5-7B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct) 原始分片以及 `manifest.json`。模型、分词器与配置摘要见 [protocol.json](collection/protocol.json)。作者源文件校验使用 `.runs/author_repo_audit` 里的四份脚本。
- `collection/A0`、`B0` 对应每组第 1–10 局，`A1`、`B1` 与 `A2`、`B2` 对应第 11–20、21–30 局。`.npz` 只含数值数组，允许 `np.load(path, allow_pickle=False)`。`_steps.csv` 的动作 0、1、2 分别为左推、滑行、右推。模型文本中的 1、2、3 在解析时减 1。`_calls.csv` 每行是一批推理，包含耗时和原始缓存摘要。
- 原始起点来自 `verified_7b.npz`。两组每步按相同的种子重新采样，分批交替先后顺序。两个策略走到不同位置后，输入自然可以不同。`state_probe` 另给两组同样的 200 条状态，使用独立的生成随机流。
- `repeat_prompt_probe.py` 复用第一次同状态回答，补充四个独立的抽样随机流。每轮 A、B 的同一批抽样种子相同。`state_probe/repeats/summary.csv` 中 `repeat_if_with_motion` 表示给定一次回答顺着运动方向推，另一轮也这么选的频率。若某一状态的五次回答中有 k 次顺向推，该状态贡献 k(k−1) 个两次均顺向推的有序对，共有 4k 个以顺向推开头的有序对。将相同滑动方向下的分子、分母各自累加后相除。这里的配对次数不能充当独立样本量。
- Transformers 4.51.3 加载 7B 时会根据 `sliding_window` 的数值发出 SDPA 滑窗兼容性提示。此权重配置的 `use_sliding_window` 为 `false`，模型实现仅在该开关打开时传入滑窗。A、B 沿用同一推理设置。

## 2　不训练的分析

以下命令按原始记录重新生成分析表和图片。使用训练环境做推理。检查点完整性核验、预训练数据时序和在线随机状态的检查随分析一起执行。

```powershell
$env:PYTHONPATH = $rl
& $py -B analyze_prompt_data.py --through 3 --lookup
& $py -B audit_prompt_budget.py
& $py -B analyze_prompt_runs.py --total 290
& $py -B check_prompt_overlap.py
& $py -B probe_prompt_transfer.py --prepare
& $py -B probe_prompt_transfer.py
& $py -B summarize_prompt_checks.py
& $py -B plot_prompt_pair.py --total 290
& $py -B verify_prompt_pair.py --deep --repeats
& $py -B verify_step567.py
```

- `analyze_prompt_data.py` 重放示范并在 320 个独立起点上测试前十局的五近邻策略，输出到 `teachers`。`audit_prompt_budget.py` 从十份训练日志复核离线步数、在线交互、额外评估及耗时，输出到 `costs`。离线用时按每个 200 步周期记录的平均单步时间累加。在线耗时取第 2 块开始至第 290 块开始的间隔，覆盖 288 块，避开首对种子在第 1 块后的断点检查。推理与训练并发，耗时只说明资源投入。
- `analyze_prompt_runs.py` 校验每组网络、目标网络、训练计数、快照与在线随机状态。权重的读取使用 [步骤 5 的代码](../../step5_probes.py)。固定起点评估用模型哈希、评估脚本哈希和逐局 CSV 哈希决定是否复用缓存。无缓存时只重新执行策略。回报 −200 可能包含第 200 步才到顶的局，固定起点成功数取环境的 `terminated` 标志。`online.csv` 不含前十个示范回报。
- `check_prompt_overlap.py` 做补充检查。将每个留出状态按教师实际看到的三位小数格式转成文字，在同一提示组中去掉文字已在前十局出现的记录。先用原来完整的评估批次推理，核对混淆矩阵与主分析相同，再对保留的行计分。不改变训练数据。
- `probe_prompt_transfer.py --prepare` 逐份核对冻结模型，记录它们对 [200 条固定状态](state_probe/selection.json) 的预测。首次执行时未查看这批状态的教师回答。再次运行会比较先前保存的选择。去掉 `--prepare` 后，读取实际教师的回答和留出轨迹。`transfer/choices.csv` 的 `actions` 是长度 200 的动作序列，按文本读取，保留开头的零。
- 训练阶段的 `author_shift` 使用动作执行后的状态配对该步动作。主动作评估给模型动作前状态。`transfer/agreement.csv` 中 `input=post` 只核对错位后的配对，动作后状态含有已执行动作的信息。五近邻有动作前和动作后两种建表方式，查询时始终给当前状态。
- `summary` 将各指标先按建模种子计算，再等权平均。`features.csv` 的 `A` 和 `B` 来自新实验，`llm`、`random`、`untrained` 分别复用步骤 5 的作者 7B 示范、随机示范、未训练网络。均读取第二隐藏层。能量是按位置与速度算出的力学近似量，`swing_steps` 是从当前状态按速度方向加速、最多跑 200 步所需的步数。线性读出按轨迹分训练集、验证集和测试集，测试分数为 R²。
- `verify_step567.py` 单独核验历史实验的清单。无需重跑原有实验。

## 3　仅在任务中断时恢复

先看已有进程、`.runs/prompt_ab/progress.json` 和 `train/<组别>_<种子>/b290/progress.json`，避免多个进程写入同一断点。只有确实缺失的步骤才需要下面的命令。

```powershell
$env:PYTHONPATH = (Resolve-Path .runs/teacher_deps).Path + ';' + $rl
& $py -B -u collect_prompt_pair.py --through 3
& $py -B -u probe_prompt_states.py
& $py -B -u repeat_prompt_probe.py

$env:PYTHONPATH = $rl
& $py -B -u launch_prompt_pair.py --total 290 --workers 4
```

推理进程复用 `.runs/prompt_ab/calls` 里的每批输入、种子和输出，只补缺失批次。完成第 1 批 10 局后即可启动 DDQN。训练程序跳过已完成且通过哈希检查的运行，未完成的任务从最近保存的环境、回放池、网络、优化器和随机状态继续。原始归档位于其他目录。两组各有 2,000 条训练转移，等长检查无需重新训练。
