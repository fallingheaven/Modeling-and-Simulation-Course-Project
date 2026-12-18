# C14 数据核验与断点恢复

[实验设计](design.zh-CN.md) · [原提示 A 的复核方式](../prompt_ab/REPRODUCE.zh-CN.md) · [主计划](../../../docs/后续实验计划.md)

本实验在 `loro_mountaincar` 目录执行。记录中的 A 表示保留原提示的 7B，C 表示使用同一提示的 14B。作者发布的 32B 短数据没有进入下列实验。`.runs` 下的生成缓存、依赖与权重、训练断点和 `.d3` 快照保留在原机。

## 只读核验

```powershell
# 请先激活实验环境
$py = 'python'
$rl = (Resolve-Path .runs/gpu_deps).Path
$env:PYTHONPATH = $rl
$env:OMP_NUM_THREADS = '16'
$env:MKL_NUM_THREADS = '16'
$env:PYTHONIOENCODING = 'utf-8'
& $py -B verify_teacher14.py --progress
& $py -B verify_teacher14.py
& $py -B verify_teacher14.py --deep
```

第一条在进行中也能用。第二条在结果齐备后重放两组 Gymnasium 轨迹，复算五轮同状态回答、回报、时间点、固定起点表现、配对差和动作计数。第三条再核对本机生成记录、训练日志、模型摘要、离线示范与在线初始化、断点承接和 GPU 环境。运行这三条不会优化策略或生成新回答。仅在原机加载本实验产生的模型和完整断点。

## 重新核对生成过程

```powershell
$env:PYTHONPATH = (Resolve-Path .runs/teacher_deps).Path + ';' + $rl
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HOME = Join-Path (Get-Location) '.runs/teacher_hf'
& $py -B -u collect_teacher14.py --through 3 --panel --verify
```

`--verify` 不加载大模型做推理。程序核验所有权重文件，按分词器和原提示重建输入，复核之前保存的输出 token、动作与每步状态。任何一批缺失都会停止检查。若只需检查分词器及 30 个起点的输入，可用 `--inputs-only`。

- [原提示配置](../prompt_ab/collection/protocol.json)与 [14B 配置](collection/protocol.json)记录模型版本、文件摘要、提示词、采样参数和推理依赖。权重来自 [Qwen2.5-14B-Instruct 官方仓库](https://www.modelscope.cn/models/Qwen/Qwen2.5-14B-Instruct)。原始文件存放在 `.runs/qwen14/verified`。`manifest.json` 中每项按 Path、Size、Sha256、Revision 顺序记录，8 个权重分片和 8 个配套文件逐个校验。下载体积是磁盘上的原始文件大小，推理另用 bitsandbytes 8 位加载。
- `collection/C0` 为第 1–10 局，`C1` 与 `C2` 为第 11–20、21–30 局。`.npz` 为数值数组，`_steps.csv` 含动作前后位置、速度、奖励、环境终止、时间截断和解析标志。模型报出的 1、2、3 分别映射至数组动作 0、1、2，即向左推、滑行、向右推。`_calls.csv` 保存生成秒数和缓存摘要。采样种子为 `42069 + 200 × 组号 + 步号 − 1`，步号从 1 起算。
- [200 个状态](../prompt_ab/state_probe/selection.json)取自作者 7B 缓存的第 11–30 局，每局各取五个左滑、五个右滑状态。五轮的独立抽样组号依次为 20–39 至 100–119，沿用 A 的分组。设某个状态五次回答中有 k 次顺势推，统计给定一次顺势推、另一次也顺势推的比例时，对相同滑动方向累加 k(k−1)，再除以该方向所有状态的 4k 之和。若一项也没有则留空。多数票需要至少三票。比较两位教师意见不同时学生的选择，会排除任一教师出现 2、2、1 分票的状态。
- 与原脚本一致，每次提问只给当前状态，数值保留三位小数。`input=pre` 检查动作前的状态，`post` 检查与训练时序相同的动作后状态。`split=new_prompt` 仅统计留出局中未在同组训练局出现过的三位小数状态描述。不同教师访问的状态分布不同，比较学生时还要看相同参照集和固定起点。

## 重建表格

```powershell
$env:PYTHONPATH = $rl
& $py -B analyze_teacher14.py --through 3 --panel
& $py -B evaluate_teacher14.py --total 290
$end = 290
if (Test-Path 'results/teacher14/train/C_42069/b1000/progress.json') {
    & $py -B evaluate_teacher14.py --total 1000
    $end = 1000
}
& $py -B analyze_teacher14_actions.py --total $end
& $py -B audit_teacher14_budget.py --total $end
& $py -B probe_teacher14_crossing.py
& $py -B inspect_teacher14_features.py
& $py -B plot_teacher14.py --total $end
& $py -B plot_teacher14_curve.py
```

这里重建分析结果与摘要，不发起训练。只需核对文件时优先运行第一节。A 的首轮回报、固定起点和隐藏层指标按摘要复用，新增模型使用相同的 64 个起点和探针。`analysis/b290` 是主比较。若触发延长，`analysis/b1000` 是包含首轮的累计结果。`fixed.csv` 按预先指定时点汇总，`first_crossings.csv` 单列首次提前到顶、首次十块均值达到 −170 的模型复测。第 1 块还没更新权重，与第 0 块的摘要须相同，固定起点只评估一次。

`teachers/directions.csv` 为看到前十局第 100 步后追加的诊断，区分左滑、右滑和零速，另外给出三位小数显示非零时的动作数。原脚本把零速也写成朝左，主分析按真实速度小于零判断左滑。此项不改动采样或主指标。

**针对本轮结果的补充检查。** `probe_teacher14_crossing.py` 读取唯一提前到顶的 42073，复测第 100、180、200、290 块的快照。使用的 940000–940319 是查表对照的 320 个起点，与主检查的 100000–100063 分开。第 180 块在训练中因首次提前到顶而入选，加测 320 个起点属于事后诊断。`inspect_teacher14_features.py` 核对步骤 5 存档的 16,384 个状态，按原有划分做第二隐藏层线性读出。用按种子排序的第一个成功起点 940002 画四个快照的路径，报告图中只展示第 180、200 块。额外检查不改任何 DDQN 权重。

所有五个主任务已结束。采集与核验阶段均使用本地权重，未启用远程模型代码。Transformers 4.51.3 对 SDPA 给出滑窗兼容提示。核对两份模型配置后，`use_sliding_window` 都是 `false`，窗口设置均大于本次实际上下文长度。

## 仅在任务未完成时恢复

采集中断时采用第二节生成环境，去掉 `--verify` 再运行 `collect_teacher14.py --through 3 --panel`。程序核对已落盘的提示、种子、在场局号和配置，逐批重放，只补缺失的生成。生成期间的状态见 `.runs/teacher14/progress.json` 及 `panel_progress.json`。

**42069 的一次恢复。** C 组该种子写入第 10 块的权重、断点和曲线后，Windows 拒绝将进度临时文件替换为目标文件。已比对第 10 块权重、优化器的第 4,742 次更新、1,990 条回放记录、随机数状态、曲线和配置，将中断现场保存在 `.runs/teacher14/resume_b10`，按[恢复记录](train/C_42069/b290/resume_b10.json)接回第 11 块。训练进度改读追加日志。该任务计时含暂停间隔，不用于比较机器速度。

训练只需第一批完整轨迹。切回 `$env:PYTHONPATH = $rl` 后，运行 `& $py -B -u launch_teacher14.py --workers 2`。启动器先核对旧 A，已有完整任务只验收，未完成任务恢复完整断点。若 C 第一批实际步数不足 2,000，启动器将自动补做按局裁齐的 Aeq。A、C 的十个主任务在前 290 块全部为 −200 时，才另用 `--total 1000` 续训。脚本会再次检查延长条件。禁止清空旧 A 或把示范回报算作在线回报。
