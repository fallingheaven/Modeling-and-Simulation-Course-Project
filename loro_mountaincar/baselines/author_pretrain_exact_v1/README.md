# Author-pretrained long-horizon experiment snapshot

This directory preserves the code and external starting weights used for
`results/author_pretrain_7b_3000_5990_cpu` on 2026-11-21.

## Starting weight

- Source: `duongnhatthang/LORO-legacy`, branch `coverage`, commit
  `b6c307ff25234776f4218d31a4500772a029eb87`
- Repository path:
  `models/MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl`
- SHA-256:
  `2521DC2988DAF967E0945692A7E3DEEAE7DFEED3B1B4D69D57A3C921C6F9A43C`
- Size: 1,090,514 bytes

The pickle was saved from CUDA and was mapped to the local CPU while loading.
Load only trusted copies of this file because loading pickle data can execute
code.

## Source hashes

- `reproduce_long_horizon.py`:
  `159293FD21B711D6B6C85D25ED2B9C4FD2821AADC87A186159277ABDEEBA94F4`
- `train.py`:
  `18D512FD22238308DD191535DEE25F42ADE36471AAE2775F885AA085EA190B16`
- `dataset_utils.py`:
  `0503570370B627618BFC2F2D598540F014D50034E0306946D7CABEE83DEAFDDF`
- `experiment_state.py`:
  `EB1CB170D0EF91E5DB16402CA0CA4D31980965BC08153AD44C52349D45ECFDC3`
- `mountaincar_core.py`:
  `8752838226081AD793F470971E49BD3E9DBCDB9812304D7868C7EF863B35DD6A`

## Reproduction command

From `loro_mountaincar`, with Python 3.10, d3rlpy 2.6.1, Gymnasium 0.29.1 and
one Torch thread:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python reproduce_long_horizon.py `
  --pretrained-model baselines/author_pretrain_exact_v1/model/MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl `
  --output-dir results/author_pretrain_7b_3000_5990_cpu `
  --stop-after-rounds 5
```

The current `run_gpu_ablation.py` entry accepts `.d3` files. Convert the
author's legacy pickle mechanically before using that entry:

```powershell
python baselines/author_pretrain_exact_v1/convert_author_pickle.py
```

The converter does not train or change parameters. The resulting
`MountainCar_ddqn_pretrain_7b_3000_steps_10.d3` must have SHA-256
`e8a674f99d11ef549c87bcb1f70e04ec736c555f750a84d9f45788e167a248ef`;
the companion `model/metadata.json` records that provenance fingerprint.

This snapshot records one local result and its provenance. It does not claim a
bit-exact reproduction of the authors' GPU run or of the hidden random history
that preceded the released cache.

## Verified archive

The complete result, source snapshot, external starting weight, input data and
console logs are stored in:

`baselines/author_pretrain_exact_v1_artifacts.zip`

- Per-file hashes: `baselines/author_pretrain_exact_v1/SHA256SUMS.txt`
- Archive checksum:
  `baselines/author_pretrain_exact_v1_artifacts.zip.sha256`
