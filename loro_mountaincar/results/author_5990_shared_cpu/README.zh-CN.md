# MountainCar 五轮长训练复现

本实验检验一个具体解释。作者发布的五条 7B、3000 步缓存各有 5990 个在线评估值，公开程序将同一个模型传给下一轮。这里让本地模型训练完全部 5990 块再交接，但 Figure 2 的指标仍只用每轮前 290 个在线点。

初始的 10 条 Qwen 轨迹、3000 步 DDQN 预训练、学习率、种子 42069、CPU 单线程和评估流程与本地短训练一致。每块在线交互 200 步，在同一个 MountainCar 环境里评估一局。轮间新建经验回放区，保留模型、优化器、环境和随机数状态。合计 29,950 块、5,990,000 个训练环境步，评估交互另计。

作者公开的 models 目录未列出脚本所需的 MountainCar 预训练模型。本地从作者的轨迹重训，并单独运行 7B 目标组。作者在其他实验组中消耗的环境和随机状态，以及论文缓存实际使用的起始权重，仍未验证。[作者在线训练代码](https://github.com/duongnhatthang/LORO-legacy/blob/main/online_main.py) · [作者模型目录](https://github.com/duongnhatthang/LORO-legacy/tree/main/models)

[运行状态](progress.json)记录最近一次写盘的块数。[在线评估记录](online_scores.csv)每行对应真实训练后的单局评估。每 50 块、每轮首块、第 290 块和轮末保存检查点；第 290、5990 块各保存一份独立模型文件。检查点包含当前轮回放区以及继续训练所需的随机状态。

完整运行结束后，程序生成 `figure2_summary.csv`、`per_round.csv`、`figure2_points.csv` 和 `comparison.png`。图中分别标注本地训练与作者缓存。累计回报按每轮的 10 个 Qwen 回报加 290 个评估回报求和，再对五轮取均值。

在项目的 `loro_mountaincar` 目录使用原 Python 环境。以下命令用于在进程中断后从已保存的检查点恢复。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python reproduce_long_horizon.py --resume
```
