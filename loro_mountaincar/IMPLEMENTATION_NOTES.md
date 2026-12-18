# 与论文、作者源码和现有 notebook 的对应关系

> 本文包含旧版实现的历史核查。搬入 Git 仓库后，主线默认改为 `author` 协议，
> 已修正下文提到的评估环境和在线阶段设种子差异。
> 旧版代码快照及结果保留；最新状态见 [新版验证记录](../docs/新版训练流程验证.md)。

## 论文依据

- Appendix A.1：Mountain Car 只观测位置和速度，动作为左/不动/右，奖励除目标外
  都是 -1；论文主实验总 episode 数为 300。
- Appendix A.1.2：d3rlpy DDQN；batch size 256，buffer 100000，epsilon 0.1，
  gamma 0.99，target update interval 1000，学习率 `5e-5`。
- 第 5 节：LORO 用 Qwen-7B 收集 10 个 episode，正文写预训练 1000 步。
- 作者缓存计算结果：1000 步五轮累计回报均值为 `-51611.6`，3000 步为
  `-45453.2`。Figure 2 的 `-45453` 对应 3000 步；正文的 1000 步对应
  Appendix 的 `-51611`。
- Appendix B：生成 token 上限 2000，top-p 0.6，top-k 0，temperature 0.9；
  动作通过回复中的最后一个数字提取。
- Appendix C.1.3：Mountain Car 系统提示词和用户提示词样本。

## 作者源码依据

本文核对的是 `duongnhatthang/LlamaGym` 仓库 `main` 分支的 Git tree
`2fb45b45b832070b7da13f36ce64c07ef47f6220`（GitHub 当前会跳转到
`LORO-legacy`）。

- `env/classic_control/mountaincar_translator.py`：观测与提示词。
- `env/translation_agent.py`：`MountainCarAgent.extract_action`。
- `llm_main.py`：Qwen 生成配置、30 episode 原始采集设置。
- `pretrain_from_llm.py`：前 10 episode、1000 个离线更新、预训练 target
  interval 200。
- `online_main.py`：epsilon-greedy DDQN、buffer、评估、LORO 与 on-policy 分支。

特别注意：`online_main.py` 只加载一次 7B 预训练模型，然后在五个循环中反复
传入同一个 DDQN 对象。该对象会被前一轮在线训练修改，因此这五条曲线并非
五个独立模型。默认实现复刻了这一行为；`--independent-seeds` 才会每轮重新
预训练。缓存中较后轮次的起始表现较好，但不能仅凭这一现象判定训练预算相同。

## 2026-11-12 运行审计发现

1. 3000 步缓存的五个数组长度均为 5990；本地参考图仅截取每轮前 290 点。
   第一个数组第一次高于 -200 的位置是第 4702 个在线点，后四个数组则均为第 1 点。
   结合模型复用逻辑，后续缓存曲线可能继承了此前长轮次的训练。因此，
   “3000 步预训练 + 五轮复用”仍不足以证明与 Figure 2 缓存的总训练量一致。
   缓存缺少完整生成元数据，这一因果解释应保留为推断。
2. 当时的旧版 `train.py` 使用单独的 `eval_env`；作者公开代码对 MountainCar 使用
   `EnvironmentEvaluator(env, n_trials=1)`，直接在训练环境评估。
   旧版独立评估环境还使用 `seed + 1`，与作者的环境初始化方式不同。
   新版 author 协议已修正这两点，但没有复刻完整实验矩阵的随机历史。
3. 独立模型的失败结果不能单独证明模型复用的重要性或性能差异的原因。

本次核对的公开源码：
[online_main.py](https://github.com/duongnhatthang/LORO-legacy/blob/main/online_main.py)。
本次运行没有中途修改训练实现或超参数；运行证据位于
`results/author_sequential_3000_cpu/`。

## 现有 `jian-mo.ipynb` 没有覆盖的部分

- 它只实现了 LLM 数据采集，没有 DDQN 预训练和在线训练。
- 它使用 Gymnasium 1.2.0，作者代码使用 Gymnasium 0.29.1。
- 它把 10 个 episode、200 步写成了完整实验；论文 Mountain Car 主实验是
  300 个 episode，单局上限才是 200 步。
- 它的动作解析优先匹配 `answer/action/choice` 标签并从后往前搜索数字；
  作者直接从整个回复中取最后一个数字。
- 它没有使用作者发布的 7B 轨迹缓存。

这些问题已在 `loro_mountaincar` 中独立修正或隔离，原 notebook 保持不变。

## 2026-12-02 数据管道审计

- 官方 LLM 数据包含 30 个 episode、6000 个 transition，每局 200 步、回报
  `-200`；动作计数为左 205、不动 243、右 5552。
- 通过按数据中的动作重放环境确认：官方 LLM 数据和 random-pretrain 数据都
  保存**动作后的下一状态**，不是动作前状态。
- 旧 `on_policy_pretrain` 控制直接使用 d3rlpy replay episode，保存的是动作前
  状态，导致 transition 错位一步。
- `collect_on_policy_episodes` 已改为重放采集动作并保存动作后状态；修正后
  6000 个 transition 与重放结果的匹配数为 100%。
- 旧 on-policy 数据预训练的 300 点和 6000 点结果保留为审计证据，但不再用于
  数据质量结论。修正后的结果和报告使用 `*_poststep_*` 路径。
- 三个预训练条件均使用 target interval 200；在线 author 协议在预训练结束后
  重新设种子。随机数流在修正后保持一致。

## 2026-12-08 协议口径结案

- 论文 MountainCar Figure 2 的 `paper_300` 是 10 个 LLM 回报加作者缓存
  前 290 个在线点，共 300 个显示点。
- 作者 `pretrain_7b_*` 缓存的 5990 个数是在线长轨迹长度，不包含 LLM
  前缀，不是论文主实验总轮数。
- 按正确公式复算，7B/1000 五轮均值为 -51611.6，7B/3000 为 -45453.2，
  分别与作者 Figure/Appendix 标注精确匹配。
- 完整证据和命令行规则见
  [`docs/协议确认-300与5990.md`](../docs/协议确认-300与5990.md)。
