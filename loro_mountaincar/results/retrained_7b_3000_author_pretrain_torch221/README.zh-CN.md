# 从作者 Qwen 轨迹重新预训练 MountainCar DDQN

本次用 seed 42069 新建 DoubleDQN，从随机初始化执行 3,000 次更新。脚本先设种子，再载入轨迹、用作者的 `get_new_dataset` 构建前 10 局的数据集，然后新建模型并调用 `fit`。原始文件有 30 局，训练使用 2,000 条样本。数据文件及上游脚本与固定提交记录的 Git blob 匹配。[原始脚本](https://github.com/duongnhatthang/LORO-legacy/blob/2fb45b45b832070b7da13f36ce64c07ef47f6220/pretrain_from_llm.py) · [实际运行脚本](pretrain_7b.py)

实际脚本相对原文件只有三处选择：环境为 MountainCar-v0，更新次数为 3,000，7B 权重保存后跳过单独的 32B 分支。保存的 pickle 包含在线网络、目标网络、Adam 和梯度步数。在线训练在独立进程里加载这份 pickle。[检查点元数据](models/metadata.json)

训练数据是作者用 Qwen2.5-7B-Instruct 采集并发布的轨迹。本实验通过同一个文件固定离线数据，未重新调用 Qwen。作者默认的 COT 采集模式给出 MountainCar 任务与三种动作，每步输入位置、速度、方向和最后一句 `Think step by step.`。本地可选采集器的系统指令比公开源码多一个空格，旧版 `jian-mo.ipynb` 还有换行和动作解析实现差异。这些采集入口均未用于本次训练。[作者译码与游戏描述](https://github.com/duongnhatthang/LORO-legacy/blob/2fb45b45b832070b7da13f36ce64c07ef47f6220/env/classic_control/mountaincar_translator.py) · [作者消息构造](https://github.com/duongnhatthang/LORO-legacy/blob/2fb45b45b832070b7da13f36ce64c07ef47f6220/env/translation_agent.py)

本次 Torch 2.2.1+cu121、NumPy 1.26.4、Gymnasium 0.29.1、d3rlpy 2.6.1，网络设备 cuda:0，OMP/MKL 线程数为 1。原始权重未参与预训练；训练结束后的比较使用固定的 10,000 个均匀采样状态，在其中 9,955 个状态上，本地重训模型与作者发布模型选择相同动作。Q 网络对应参数的最大绝对差约 0.0038823。
