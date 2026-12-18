# Diagnostic only

These four runs were stopped from the primary analysis because d3rlpy
`MDPDataset` construction consumed different global RNG streams for the LLM
and random families before pretraining. Their transition corpora are valid,
but cross-family optimization trajectories are not RNG-controlled.

Do not use this directory for transition conclusions. Use
`results/gpu_transition_ablation_6000_controlled_seed/` instead.
