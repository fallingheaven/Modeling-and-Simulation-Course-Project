# Transition 时序 A/B：seed 42069（统一预训练随机流）

更新日期：2026-12-05

四组使用相同 seed、10 个数据 episode、3000 个离线更新和 5990 个在线块。
每组语料同时生成 `standard` 与 `author_shift`；动作、奖励、终止边界完全
来自同一底稿。DDQN 训练和推理使用 `cuda:0`，Gym 环境在 CPU。

## 语料一致性

| 数据族 | 两格式共享语料 SHA-256 |
|---|---|
| LLM | `5b4c1808b8c17f3d0591d0c3bf10b76dcd77205f0881625ce1f35dd549cea456` |
| Random | `8c902fe64e705c8604f98b4b4a83eeac338bbd2e765546fe53103d6e817db5bb` |

## 条件

| 条件 | 格式 | 累计回报 | 首次改善 | 达到 -170 | 曲线面积 | 最后 500 | 固定起点成功 |
|---|---|---:|---:|---:|---:|---:|---:|
| LLM-standard | standard | -846341.0 | 551 | 1007 | 351659 | -131.83 | 64/64 |
| LLM-author-shift | author_shift | -943316.0 | 1115 | 2375 | 254684 | -131.97 | 64/64 |
| Random-standard | standard | -1198000.0 | 未改善 | 未达到 | 0 | -200.00 | 0/64 |
| Random-author-shift | author_shift | -1198000.0 | 未改善 | 未达到 | 0 | -200.00 | 0/64 |

## 配对差值

| 比较 | 累计回报差 | 曲线面积差 | 达到 -170 时间差 | 固定起点成功差 |
|---|---:|---:|---:|---:|
| LLM standard effect | 96975.0 | 96975 | -1368 | 0 |
| Random standard effect | 0.0 | 0 | 0 | 0 |
| LLM-random under standard | 351659.0 | 351659 | -4983 | 64 |
| LLM-random under author-shift | 254684.0 | 254684 | -3615 | 64 |

差值均为“候选减对照”。时间为正表示候选更慢，负表示更快。

## 当前判断

切换到 standard 后，LLM 相对 random 的排序发生变化的指标为：
**无主要指标**。因此本轮预注册判定为
**冻结 standard，暂不扩展五 seed**。

统一预训练随机流后，历史上 random 优于 LLM 的排序没有复现；因此
transition 的一步错位不能解释原排序。standard 符合 d3rlpy 的动作前状态
语义，后续主实验使用 standard。

这是单 seed 筛选，不能代替跨 seed 统计。最终格式冻结、是否扩展 42070–42073，
必须结合最终成功率、阈值时间、曲线面积和语料审计共同判断。

## 文件

- `condition_summary.csv`：四组主指标。
- `paired_comparisons.csv`：格式效应与数据族排序差值。
- `all_curves.csv`：四组完整在线曲线。
- `transition_ablation_comparison.png`：学习曲线与样本效率。
- `summary.json`：包含语料哈希、源 metadata 和机器决策。
