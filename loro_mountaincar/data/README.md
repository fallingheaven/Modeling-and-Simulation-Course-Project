# MountainCar data

Place the authors' released Qwen2.5-7B dataset here:

`MountainCar_Qwen2.5-7B-Instruct_Neps_30_20250415095844.pkl`

Official source:

https://github.com/duongnhatthang/LlamaGym/blob/main/data/MountainCar_Qwen2.5-7B-Instruct_Neps_30_20250415095844.pkl

The file is a `d3rlpy.dataset.MDPDataset` containing 30 LLM episodes. LORO's
main setting selects the first 10 episodes for the 1000-step offline DDQN
pretraining stage. The repository's original filename and timestamp are kept
unchanged.

Included copy:

- Size: 442698 bytes
- SHA-256: `1f7cf717b310655fa697fb4194a259e49559402a95f9271d13c98c4c22e8c2f2`
- Episodes: 30
- Transitions: 6000
- Episode returns and lengths: `-200` and `200` for every cached episode
- Action distribution: 205 left, 243 neutral, 5552 right

To regenerate trajectories instead, install `requirements-llm.txt` and run:

```powershell
python collect_llm_data.py
```

The optional file `cache_MountainCar_Neps_10.pkl` is the authors' released
evaluation cache. It stores the original five sequential curves for LORO,
on-policy, mix, and pretraining ablations. Some arrays contain 5,990 or 6,000
evaluation points because the released script was also used for the long
ablation runs; it is not required by `train.py`.

- Size: 1889608 bytes
- SHA-256: `20e5e5d88d73e77447a54dc6108740876b5df94ee8c900904fd6aeeb55359dc8`

Protocol clarification: `pretrain_7b_*` arrays contain 5,990 **online**
points. The paper's Figure 2 `paper_300` metric is the 10 LLM returns
(all `-200` for this dataset) plus the first 290 online points. Do not sum
the first 300 array entries. The authoritative explanation is
[`docs/协议确认-300与5990.md`](../../docs/协议确认-300与5990.md).
