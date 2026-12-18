"""Post-hoc FIFO residence bounds, interval interaction and b500 evaluations.

Never update DDQN. Simulate only the writer's data structure with dummy inputs.
The synthetic traces check the two occupancy extremes, not any learned policy.
"""
from pathlib import Path

import d3rlpy
import gymnasium as gym
import numpy as np
import pandas as pd

from analyze_step5_features import model_steps
from analyze_step5_mix_sources import ARMS, EXTRA, N
from experiment_state import atomic_csv, atomic_json
from probe_step5_mix import DEST as PROBES, META, run_dir
from run_step5_boundary import ROOT, SEEDS, check, initial_state, new_buffer, read, sha
from step5_metrics import SUMMARY, fixed_eval, valid_rewards
from train import ExperimentConfig

OUT = SUMMARY / "fifo"
LIMIT = 100_000
PREFILL = 2_000
STEPS = 200
FULL_THROUGH = (LIMIT - PREFILL) // STEPS
EMPTY_BY = (LIMIT + STEPS - 2) // (STEPS - 1)
TIMES = (0, 1, 10, 100, 290, FULL_THROUGH, 491, 500, 501, 502, EMPTY_BY)
STAGES = (("retained", 1, FULL_THROUGH), ("eviction", FULL_THROUGH + 1, EMPTY_BY),
          ("replaced", EMPTY_BY + 1, N))


def retained(n):
    """Each completed terminal episode contributes its full length.
    At most one trailing incomplete episode per block can cost one item.
    """
    check(n >= 0, "negative block")
    def remaining(new):
        return max(0, min(PREFILL, LIMIT - new))
    return remaining(n * STEPS), remaining(n * (STEPS - 1))


def writer_check():
    """Use the installed replay buffer, not a reimplementation of its deque."""
    cfg = ExperimentConfig(device="cuda")
    check(cfg.buffer_size == LIMIT and cfg.max_episode_len == STEPS, "buffer size or steps")
    check(d3rlpy.__version__ == "2.6.1", "writer version")
    env = gym.make(cfg.env_id)
    try:
        check(env.spec.max_episode_steps == STEPS, "time limit")
        filler = np.zeros(2, dtype=np.float32)
        table = []
        # End at step 200, time out, or finish at 199 leaving a single pending state.
        for mode in ("terminal", "timeout", "pending"):
            replay = new_buffer(env, cfg)
            demo = d3rlpy.dataset.Episode(
                observations=np.zeros((STEPS, 2), np.float32),
                actions=np.zeros((STEPS, 1), np.int64),
                rewards=np.full((STEPS, 1), -1., np.float32), terminated=True)
            for _ in range(PREFILL // STEPS):
                replay.append_episode(demo)
            check(replay.transition_count == PREFILL, "seed count")
            for t in range(EMPTY_BY + 1):
                if t:
                    for j in range(1, STEPS + 1):
                        replay.append(filler, 0, -1.)
                        if mode == "pending" and j == STEPS - 1:
                            replay.clip_episode(True)
                    if mode != "pending":
                        replay.clip_episode(mode == "terminal")
                    replay.clip_episode(False)
                if t not in TIMES:
                    continue
                # Only the oldest 2,000 entries could be from the prefilling episode.
                count = sum(replay.buffer[i][0] is demo for i in range(PREFILL))
                low, high = retained(t)
                check(low <= count <= high, "FIFO bound")
                if mode != "pending":
                    check(count == (low if mode == "terminal" else high), "FIFO extremum")
                table.append(dict(writer_case=mode, block=t, prefill_min=low,
                                  prefill_max=high, observed=count, occupancy=replay.transition_count))
    finally:
        env.close()
    return pd.DataFrame(table)


def interaction(source):
    # Common budgets, no demonstrations in the score. Four conditions per seed.
    arms = ["mix200", "mix1000", "online200", "online1000"]
    data = source[source.arm.isin(arms)]
    wide = data.pivot(index=["horizon", "seed"], columns="arm", values="mean")
    check(sorted(wide.columns) == sorted(arms) and not wide.isna().any().any(),
          "four complete settings required")
    result = pd.DataFrame(dict(gap_1000=wide.mix1000 - wide.online1000,
                               gap_200=wide.mix200 - wide.online200,
                               change_mix=wide.mix200 - wide.mix1000,
                               change_online=wide.online200 - wide.online1000))
    result["interaction"] = result.gap_200 - result.gap_1000
    np.testing.assert_allclose(result.interaction, result.change_mix - result.change_online,
                               rtol=0, atol=1e-10)
    return result.reset_index()


def evaluate(arm, seed):
    """Evaluate a saved b500 network with the same 64 held-out starts."""
    check(arm in (*ARMS, *EXTRA) and seed in SEEDS, "unknown run")
    folder = run_dir(arm, seed)
    progress = read(folder / "progress.json")
    check(progress["status"] == "complete" and progress["seed"] == seed and progress["arm"] == arm,
          "run identity")
    path = folder / "models/b500.d3"
    steps = 500 * STEPS - (258 if arm == "online200" else 0)
    check(model_steps(initial_state(path)) == steps, "b500 optimizer count")
    return fixed_eval(path, arm, seed).assign(block=500)


def main():
    checks = writer_check()
    interval = pd.read_csv(SUMMARY / "controls/interval_only/by_seed.csv")
    crossed = interaction(interval)
    check(len(crossed) == 4 * len(SEEDS), "four budgets")
    stats = crossed.groupby("horizon").agg(
        gap_1000=("gap_1000", "mean"), gap_200=("gap_200", "mean"),
        change_mix=("change_mix", "mean"), change_online=("change_online", "mean"),
        mean=("interaction", "mean"), sd=("interaction", "std"), median=("interaction", "median"),
        positive=("interaction", lambda v: int((v > 0).sum())),
        tied=("interaction", lambda v: int((v == 0).sum()))).reset_index()

    ref = read(PROBES / "audit.json")
    check(ref["by_seed"] == sha(PROBES / "by_seed.csv") and
          ref["sources"] == sha(META / "sources.csv"), "probe and run records")
    probes = pd.read_csv(PROBES / "by_seed.csv")
    models = probes[probes.block.eq(500)].set_index(["arm", "seed"], verify_integrity=True)
    ends = pd.read_csv(META / "by_seed.csv").set_index(["arm", "seed", "horizon"], verify_integrity=True)
    traces = pd.read_csv(META / "sources.csv").set_index(["arm", "seed"], verify_integrity=True)
    rows, evaluations = [], []
    for arm in (*ARMS, *EXTRA):
        for seed in SEEDS:
            folder = run_dir(arm, seed)
            source = traces.loc[(arm, seed)]
            check(sha(folder / "online_scores.csv") == source.curve_sha256 and
                  sha(folder / "provenance.json") == source.provenance_sha256, "FIFO source")
            check(source.entries == (0 if arm == "online200" else PREFILL), "initial buffer")
            values = valid_rewards(pd.read_csv(folder / "online_scores.csv").reward[:N], N)
            fixed = evaluate(arm, seed)
            check(fixed.model_sha256.eq(models.loc[(arm, seed)].model_sha256).all(), "b500 identity")
            check(fixed.success.eq(fixed.peak.ge(.5)).all(), "flag/peak")
            evaluations.append(fixed)
            first = np.flatnonzero(pd.Series(values).rolling(10).mean().ge(-170))
            when = first[0] + 1 if len(first) else None
            known = ends.loc[(arm, seed, N)]
            check((when or N) == known.restricted170 and bool(when) == known.reached_170,
                  "first crossing")
            row = dict(arm=arm, seed=seed, first_170=when,
                       fixed290=ends.loc[(arm, seed, 290)].fixed64, fixed500=int(fixed.success.sum()),
                       fixed1000=known.fixed64, model500_sha256=fixed.model_sha256.iloc[0])
            for name, start, end in STAGES:
                row[name] = values[start - 1:end].mean()
                row[name + "_first"] = int(when is not None and start <= when <= end)
            np.testing.assert_allclose(sum(row[k] * (b - a + 1) for k, a, b in STAGES),
                                       known.online_cumulative_return, rtol=0, atol=1e-7)
            rows.append(row)
    by_seed = pd.DataFrame(rows)
    fixed = pd.concat(evaluations, ignore_index=True)
    check(len(fixed) == 64 * len(SEEDS) * 6, "fixed coverage")
    columns = {k: "mean" for k, _, _ in STAGES}
    columns.update({k + "_first": "sum" for k, _, _ in STAGES})
    columns.update({f"fixed{n}": "sum" for n in (290, 500, 1000)})
    summary = by_seed.groupby("arm", sort=False).agg(columns).reset_index()
    OUT.mkdir(exist_ok=True, parents=True)
    tables = dict(by_seed=by_seed, summary=summary, fixed500=fixed, writer_bounds=checks,
                  interaction_by_seed=crossed, interaction_summary=stats)
    for name, frame in tables.items():
        atomic_csv(OUT / f"{name}.csv", frame)
    lib = Path(d3rlpy.__file__).parent
    files = ["dataset/buffers.py", "dataset/writers.py", "dataset/replay_buffer.py",
             "algos/qlearning/base.py"]
    atomic_json(OUT / "audit.json", dict(
        fifo_capacity=LIMIT, prefilled=PREFILL, full_through=FULL_THROUGH, empty_by=EMPTY_BY,
        fixed500=len(fixed), runs=len(by_seed), sources=ref["sources"], probes=ref["by_seed"],
        d3rlpy=d3rlpy.__version__, library={s: sha(lib / s) for s in files},
        script=sha(Path(__file__)), evaluator=sha(ROOT / "compare_pretrain_repeats.py"),
        results={k: sha(OUT / f"{k}.csv") for k in tables}))
    print(summary.round(3).to_string(index=False))
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
