# GPU-pretrained long-horizon experiment snapshot

This directory preserves the GPU pretraining and online training code used for
`results/gpu_pretrain_7b_3000_5990_cpu` on 2026-11-22.

## Environment

- Python 3.10.19 from `wsy`
- Torch 2.5.1+cu121
- CUDA 12.1
- d3rlpy 2.6.1
- Gymnasium 0.29.1
- NumPy 2.2.6
- NVIDIA GeForce RTX 4090, compute capability 8.9

d3rlpy and Gymnasium were installed into the ignored project-local directory
`.runs/gpu_deps`; the existing Conda environment was not modified.

## Pretraining

- Input: the first 10 episodes from the authors' released Qwen2.5-7B data,
  2000 transitions.
- DDQN: batch 256, gamma 0.99, learning rate 5e-5, target update interval 200.
- Training: 3000 steps, seed 42069, CUDA device `cuda:0`.
- Pretrained model SHA-256:
  `B7A6F142D5E13F6F96E43EFE6AEE711A2A90159A351160343235DF5724D578FD`
- Pretraining completed in approximately 14.6 seconds.

## Source hashes

- `pretrain_gpu.py`:
  `BAACE24D93DFA0D699CA3D49E9E31E5827B02CF470AE0BF61C2E2B096CE99B50`
- `reproduce_long_horizon.py`:
  `EA88B726E207FC4A3C353290DF63D42830428591B2C897DAE32E4758B8FE2138`
- `train.py`:
  `18D512FD22238308DD191535DEE25F42ADE36471AAE2775F885AA085EA190B16`
- `dataset_utils.py`:
  `0503570370B627618BFC2F2D598540F014D50034E0306946D7CABEE83DEAFDDF`
- `experiment_state.py`:
  `EB1CB170D0EF91E5DB16402CA0CA4D31980965BC08153AD44C52349D45ECFDC3`
- `mountaincar_core.py`:
  `8752838226081AD793F470971E49BD3E9DBCDB9812304D7868C7EF863B35DD6A`

The complete result, models, logs and pretraining artifacts are archived next
to this directory. Per-file hashes are in `SHA256SUMS.txt`; the archive checksum
is stored in `../gpu_pretrain_v1_artifacts.zip.sha256`.
