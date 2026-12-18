# Figure 3 五轮 ×300 点结果

更新日期：2026-11-30

## 条件

- seed 42069 是基础 seed；独立条件使用在线 seed 42069–42073。
- `LORO shared` 只加载一次 GPU 42069 权重，五轮连续修改同一个模型。
- `LORO reload` 每轮重新加载同一 GPU 42069 权重，并使用新的在线 seed。
- `LORO-mix` 不预训练，只把前 10 条 LLM episode 放入在线 buffer。
- `On-policy` 不使用 LLM 数据或预训练。

## 汇总

| 条件 | 累计回报均值 | 样本标准差 | 首次改善点 | 改善点数 | 最后 10 点均值 | target interval |
|---|---:|---:|---:|---:|---:|---:|
| LORO shared | -60000.0 | 0.0 | 未改善 | 0 | -200.00 | 200 |
| LORO reload | -59555.6 | 608.9 | 153 | 65 | -193.26 | 200 |
| LORO-mix | -60000.0 | 0.0 | 未改善 | 0 | -200.00 | 1000 |
| On-policy | -59951.8 | 107.8 | 15 | 11 | -200.00 | 1000 |

`LORO shared` 的五轮是相互关联样本，标准差只作描述，不能当作五种子的抽样误差。
`LORO reload` 虽然每轮重新加载权重，但五个运行共享同一个外部预训练权重，
因此它们不是五个独立预训练 seed。

## Protocol 筛选比较

| 比较 | 候选减对照 | 正方向轮数 | 通过 3/5 门槛 |
|---|---:|---:|---:|
| LORO reload - LORO-mix | 444.4 | 2/5 | False |
| LORO reload - On-policy | 396.2 | 2/5 | False |
| LORO-mix - On-policy | -48.2 | 0/5 | False |

“通过”只是 Protocol v1.0 的探索性晋级条件，不是显著性检验。

## 解释

本次短训练中，没有任何核心比较同时达到“均值更高且至少 3/5 轮同方向”。
因此 Figure 3 在当前 300 点预算下没有给出预训练必要性的稳健信号：

- `LORO reload` 的平均回报高于 `LORO-mix` 和 `On-policy`；
- 收益集中于 seed 42070、42071 的少数轮次，方向一致性不足；
- `LORO-mix` 五轮全部停留在 -200；
- `On-policy` 只有 seed 42073 出现少量改善；
- shared LORO 五轮全部停留在 -200，不能与独立 seed 条件配对。

此外，LORO 继续使用预训练模型的 target interval 200，而
loro-mix/on-policy 使用在线新建模型的 1000。因此三个方法的差异是“整套方法
配置”的差异，不能全部归因于 LLM 数据或预训练本身。按 Protocol v1.0，本组
不晋级长训练，也不宣称预训练带来稳定收益。

## 文件

- `all_curves.csv`：四组共 6000 个曲线点。
- `per_run.csv`：20 个运行/轮次的指标。
- `condition_summary.csv`：条件汇总。
- `paired_comparisons.csv`：预注册配对比较与晋级结果。
- `figure3_comparison.png`：均值曲线和逐轮累计回报。
- `summary.json`：机器可读汇总和已知混淆因素。
