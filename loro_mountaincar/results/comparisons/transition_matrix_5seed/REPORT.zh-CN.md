# 完整受控 transition 矩阵：五 seed

更新日期：2026-12-06

这是完整的 2 × 2 × 5 因子实验：

- 数据族：LLM / random；
- transition：standard / author-shift；
- 独立 seed：42069–42073。

所有条件使用 3000 个离线更新、5990 个在线块和 `cuda:0`。每个 seed 的
两种 transition 来自同一 transition 底稿。所有组在数据构造后统一重置
预训练 RNG，并在预训练后统一重置在线 RNG。LLM 数据回放固定使用数据采集
seed 42069；42070–42073 是该扩展实验的独立模型/在线 seed。

## 条件汇总

| 条件 | 累计回报均值 | 样本标准差 | 达到 -170 | 曲线面积均值 | 达到 -170 均值 | 固定起点成功 |
|---|---:|---:|---:|---:|---:|---:|
| LLM-standard | -1042951.8 | 173463.4 | 3/5 | 155048 | 3612 | 182/320 |
| LLM-author-shift | -905779.2 | 37704.2 | 5/5 | 292221 | 1630 | 320/320 |
| Random-standard | -1098787.8 | 221743.5 | 1/5 | 99212 | 4917 | 64/320 |
| Random-author-shift | -1019779.2 | 193503.6 | 3/5 | 178221 | 3509 | 192/320 |

## 逐 seed

| 条件 | seed | 累计回报 | 达到 -170 | 曲线面积 | 固定起点 |
|---|---:|---:|---:|---:|---:|
| LLM-standard | 42069 | -846341.0 | 1007 | 351659 | 64/64 |
| LLM-standard | 42070 | -869384.0 | 515 | 328616 | 54/64 |
| LLM-standard | 42071 | -1197468.0 | 5990 | 532 | 0/64 |
| LLM-standard | 42072 | -1103633.0 | 4559 | 94367 | 64/64 |
| LLM-standard | 42073 | -1197933.0 | 5990 | 67 | 0/64 |
| LLM-author-shift | 42069 | -943316.0 | 2375 | 254684 | 64/64 |
| LLM-author-shift | 42070 | -935243.0 | 408 | 262757 | 64/64 |
| LLM-author-shift | 42071 | -918451.0 | 2241 | 279549 | 64/64 |
| LLM-author-shift | 42072 | -859824.0 | 1324 | 338176 | 64/64 |
| LLM-author-shift | 42073 | -872062.0 | 1802 | 325938 | 64/64 |
| Random-standard | 42069 | -1198000.0 | 5990 | 0 | 0/64 |
| Random-standard | 42070 | -1197991.0 | 5990 | 9 | 0/64 |
| Random-standard | 42071 | -1197827.0 | 5990 | 173 | 0/64 |
| Random-standard | 42072 | -1198000.0 | 5990 | 0 | 0/64 |
| Random-standard | 42073 | -702121.0 | 627 | 495879 | 64/64 |
| Random-author-shift | 42069 | -1198000.0 | 5990 | 0 | 0/64 |
| Random-author-shift | 42070 | -1197970.0 | 5990 | 30 | 0/64 |
| Random-author-shift | 42071 | -884894.0 | 1475 | 313106 | 64/64 |
| Random-author-shift | 42072 | -1056544.0 | 3919 | 141456 | 64/64 |
| Random-author-shift | 42073 | -761488.0 | 169 | 436512 | 64/64 |

## 方向一致性

- LLM-standard 累计回报优于 Random-standard：**4/5**。
- LLM-author-shift 累计回报优于 Random-author-shift：**3/5**。
- standard 优于 author-shift（LLM）：**2/5**。
- standard 优于 author-shift（Random）：**1/5**。

## 判断

LLM 相对 random 的优势没有同时在两种格式下达到 4/5 方向一致，必须报告 seed 异质性。

standard 在 LLM 中胜过 author-shift 的 seed 数为
**2/5**，在 random 中为
**1/5**。因此
author-shift 在 **7/10** 个同数据族配对中表现更好。

`standard` 仍是 d3rlpy 语义上正确的 canonical 格式，但五 seed 数据不支持
“standard 普遍提高学习性能”。论文数值复现必须继续单独保留
`author_shift`，任何新性能结论都应同时报告两种格式，或明确说明选用格式。

五 seed 仍是项目扩展样本，且 random 数据由各自 seed 生成；结论只适用于
这组预注册流程，不外推到所有随机初始化。

## 文件

- `condition_summary.csv`：条件级均值、样本标准差和成功数。
- `per_seed.csv`：20 个条件的完整主指标。
- `paired_comparisons.csv`：逐 seed 配对差值。
- `all_curves.csv`：全部 5990 点在线曲线。
- `transition_matrix_5seed.png`：逐 seed 回报、面积和平均学习曲线。
- `summary.json`：机器可读结果和方向计数。
