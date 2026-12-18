# MountainCar LORO reproduction

See [Chinese instructions](README.zh-CN.md) for setup, commands and result provenance.

The current default `--protocol author` uses d3rlpy's `EnvironmentEvaluator` on
its training environment, including the evaluator's NumPy RNG draws. LORO reseeds
at the offline-to-online boundary, matching the separate script stages. Shared
rounds do not reseed. `--protocol legacy` preserves the earlier local evaluation
and RNG behavior; `--independent-seeds` creates a fresh model for each LORO round.

The implementation runs one method at a time. It does not reproduce the global
RNG history of all experiments preceding that method in the authors' full script.

Every completed round saves curves and a model. `--resume`, with the original
arguments, restores the last complete round including optimizer, environment and
RNG states. An interrupted round is rerun. `--stop-after-runs N` allows a planned
round-boundary stop. Code/data/config/environment mismatches are rejected, as are
nonempty output directories without `--resume`. Load only trusted checkpoints.

Historical results remain unchanged:

- Local legacy sequential run, 3000 pretraining steps: mean return **-46363.4**.
- Authors' cache prefixes, 3000-step setting: **-45453.2**, not local retraining.
- Local legacy independent models, 1000 pretraining steps: **-60000**.

The updated author protocol has passed smoke and deterministic resume tests.
All three five-round experiments are complete: shared LORO **-59989.4**,
independent LORO **-59385.4**, independent DDQN **-59996.4**. Most of the independent
LORO improvement comes from one seed; stable paper-level gains are not reproduced.
See [full results](results/author_protocol_comparison/REPORT.zh-CN.md). The cache has
5990 online points per round, but reference plots take only the first 290.
Training-budget equivalence remains unresolved.

The original training sources are preserved in `baselines/20261112_legacy/`.
[Validation notes](../docs/新版训练流程验证.md) describe changes and limitations.
[Author source and data](https://github.com/duongnhatthang/LORO-legacy).
