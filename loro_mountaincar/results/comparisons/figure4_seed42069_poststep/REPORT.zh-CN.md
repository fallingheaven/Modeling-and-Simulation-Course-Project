# Figure 4 五轮 ×300 点结果

更新日期：2026-11-30

## 条件

- 三个预训练条件统一使用 CPU 预训练、seed 42069–42073、3000 个离线更新。
- `LLM pretrain` 使用 Qwen2.5-7B 的前 10 个 LLM episode。
- `Random pretrain` 使用 10 个均匀随机策略 episode。
- `On-policy pretrain` 先用在线 DDQN 采集 10 个 episode，再用这些轨迹离线
  预训练一个新的 DDQN。
- `Pure LLM` 和 `Pure random` 是描述性下界，不训练模型。
- `On-policy baseline` 复用 Figure 3 的纯在线 DDQN，仅作参照。

## 汇总

| 条件 | 累计回报均值 | 样本标准差 | 首次改善点 | 改善点数 | 最后 10 点均值 | target interval |
|---|---:|---:|---:|---:|---:|---:|
| LLM pretrain | -59730.2 | 603.3 | 116 | 36 | -196.16 | 200 |
| Random pretrain | -59828.0 | 270.4 | 56 | 22 | -200.00 | 200 |
| On-policy pretrain | -59997.8 | 4.9 | 274 | 4 | -199.82 | 200 |
| Pure LLM | -60000.0 | 0.0 | 未改善 | 0 | -200.00 | — |
| Pure random | -60000.0 | 0.0 | 未改善 | 0 | -200.00 | — |
| On-policy baseline | -59951.8 | 107.8 | 15 | 11 | -200.00 | 1000 |

## Protocol 筛选比较

| 比较 | 候选减对照 | 正方向轮数 | 通过 3/5 门槛 |
|---|---:|---:|---:|
| LLM pretrain - Random pretrain | 97.8 | 1/5 | False |
| LLM pretrain - On-policy pretrain | 267.6 | 1/5 | False |
| Random pretrain - Pure random | 172.0 | 2/5 | False |
| On-policy pretrain - On-policy baseline | -46.0 | 1/5 | False |

“通过”只是 Protocol v1.0 的探索性晋级条件，不是显著性检验。

## 解释边界

三个预训练条件均使用相同设备、预训练更新数和 target interval 200，因此
LLM/Random/On-policy 数据质量比较不再同时改变设备。只有通过 3/5 方向的
比较才进入独立 seed 扩展或长训练；没有通过的比较按协议停止，不挑选单次
最优 seed。

`On-policy pretrain` 的采集规则是本项目对论文“On-policy data”的明确操作化：
先用在线 DDQN 采集 10 个 episode，再从零离线预训练。该定义和结果共同保存，
避免把在线训练本身误写成离线数据。

## 文件

- `all_curves.csv`：六组共 9000 个曲线点。
- `per_run.csv`：30 个运行/轮次的指标。
- `condition_summary.csv`：条件汇总。
- `paired_comparisons.csv`：预注册比较与晋级结果。
- `figure4_comparison.png`：均值曲线和逐轮累计回报。
- `summary.json`：机器可读汇总和操作化定义。
