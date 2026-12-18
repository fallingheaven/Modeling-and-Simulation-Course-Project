"""Audit matched carry/reset windows after actual 5,990-block histories."""
import argparse
import numpy as np
import pandas as pd

from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import (ARMS, BASE, BLOCKS, MATRIX, ROOT, SEED, SEEDS,
                                WIDTH, check, read, sha, source, workdir)
from step5_metrics import (SUMMARY, completed, display, fixed_eval, matched_pair, paired_stats,
                           same_model, summary_window, valid_rewards)

OUT = SUMMARY / "boundaries"


def branch(arm, seed, k, mode, original):
    length = BLOCKS if mode == "carry" and seed == SEED else WIDTH
    path = workdir(arm, seed, k, mode)
    p, audit = completed(path, length, "online_scores.csv", f"models/b{length}.d3",
                         "run_step5_boundary.py")
    check(audit["config"] == dict(arm=arm, seed=seed, mode=mode, segment=k, blocks=length),
          "boundary config")
    fp = audit["fingerprint"]
    initial = original / "models/initial.d3"
    if k == 2:
        parent, prev_model = original, original / "models/round_01.d3"
    else:
        parent = workdir(arm, seed, k-1, "carry")
        prev_model = parent / "models/b5990.d3"
    check(fp["parent"] == parent.relative_to(ROOT).as_posix() and
          fp["parent_sha256"] == sha(parent / "checkpoint.pkl") and
          fp["parent_model_sha256"] == sha(prev_model) and fp["initial_sha256"] == sha(initial),
          "boundary input")
    # The empty replay buffer cannot support a 256-sample update in the first 200 steps.
    same_model(prev_model if mode == "carry" else initial, path / "models/b1.d3")
    prefix = audit["initial_returns"]
    np.testing.assert_array_equal(prefix, [-200.] * 10)
    curve = pd.read_csv(path / "online_scores.csv")
    np.testing.assert_array_equal(curve.block, np.arange(1, length+1))
    online = valid_rewards(curve.reward, length)
    metrics = summary_window(prefix, online)
    check(metrics["score"] == p["paper_300"] and online[0] == p["first_online"], "scoring")
    return audit, metrics, online


def parent_fixed(arm, seed):
    df = pd.read_csv(MATRIX / "fixed_starts.csv")
    fixed = df[(df.training_seed == seed) & (df.run == ARMS[arm])].copy()
    check(len(fixed) == 64, "parent fixed starts")
    return fixed.assign(run=arm, segment=1)


def difference(audit, carry, reset, successes):
    return dict(**audit, prior_fixed64=successes,
                first_carry=carry["first_online"], first_reset=reset["first_online"],
                carry=carry["score"], reset=reset["score"],
                delta=carry["score"]-reset["score"],
                first10_delta=carry["first10"]-reset["first10"],
                first50_delta=carry["first50"]-reset["first50"])


def compare_published(points, pairs):
    """Match display positions. The online paths do not have common RNG draws."""
    ref = pd.read_csv(BASE / "author_audit/paper_points.csv")
    ref = ref[ref.condition.eq("llm")].rename(columns={"round":"segment","reward":"author"})
    local = points[(points.arm=="llm")&(points.seed==SEED)&(points["mode"]=="carry")]
    result = ref[["segment","point","phase","author"]].merge(
        local[["segment","point","reward"]].rename(columns={"reward":"local"}),
        on=["segment","point"], validate="1:1").sort_values(["segment","point"])
    check(len(result)==1500 and (result.phase.eq("online")==result.point.gt(10)).all(),
          "published window alignment")
    result["delta"] = result.local-result.author
    result["absolute"] = result.delta.abs()
    check(result[result.phase=="prefix"].delta.eq(0).all(), "prefix mismatch")
    by_segment = result.groupby("segment").agg(author=("author","sum"),local=("local","sum"),
                                               delta=("delta","sum"))
    online = result[result.phase=="online"].groupby("segment").agg(
        online_mae=("absolute","mean"),same_online=("delta",lambda v:v.eq(0).sum()),
        max_error=("absolute","max"))
    counter = pairs[pairs.arm=="llm"].set_index("segment")[["carry","reset","delta"]]
    np.testing.assert_array_equal(by_segment.loc[2:,"local"],counter.carry)
    return result, by_segment.join(online).join(
        counter.drop(columns=["carry"]).rename(columns={"delta":"carry_minus_reset"})).reset_index()


def main(full):
    out = OUT
    if not full and (OUT / "audit.json").exists() and read(OUT / "audit.json")["full"]:
        out = OUT / "first_boundary"
    out.mkdir(exist_ok=True, parents=True)
    early, later, stats, points, full_fixed, curves = [], [], [], [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            orig, _, _ = source(arm, seed)
            fixed = parent_fixed(arm, seed)
            parent_success = int(fixed.success.sum())
            first = pd.read_csv(orig / "curve_points.csv").reward.to_numpy()
            valid_rewards(first, 6000)
            np.testing.assert_array_equal(first[:10], [-200.] * 10)
            np.testing.assert_array_equal(first[10:], pd.read_csv(orig / "online_scores.csv").reward)
            if full and seed == SEED:
                full_fixed.append(fixed.assign(model_sha256=sha(orig / "models/round_01.d3")))
            def log(online, k, mode, fixed64):
                info = dict(arm=arm, seed=seed, segment=k, mode=mode)
                stats.append(dict(**info, **summary_window(first[:10], online),
                                  final_fixed64=fixed64))
                points.append(pd.DataFrame(dict(point=np.arange(1,301),
                                                reward=display(first[:10], online), **info)))
                if full and mode == "carry" and seed == SEED:
                    curves.append(pd.DataFrame(dict(block=np.arange(1,BLOCKS+1),
                                                    reward=online, **info)))
            log(first[10:], 1, "carry", parent_success)
            for k in range(2, 6 if seed == SEED and full else 3):
                a, ca, online = branch(arm, seed, k, "carry", orig)
                b, cb, reset = branch(arm, seed, k, "reset", orig)
                pair = matched_pair(a, b, long=True)
                row = difference(pair, ca, cb, parent_success)
                (early if k == 2 else later).append(row)
                if full and seed == SEED:
                    path = workdir(arm, seed, k, "carry") / "models/b5990.d3"
                    fixed = fixed_eval(path, arm, seed).assign(segment=k)
                    full_fixed.append(fixed)
                    parent_success = int(fixed.success.sum())
                else:
                    parent_success = None
                log(online, k, "carry", parent_success)
                log(reset, k, "reset", None)
    pairs = pd.DataFrame(early)
    check(len(pairs) == len(ARMS)*len(SEEDS) and not pairs.duplicated(["arm","seed"]).any(),
          "missing pairs")
    summary = pairs.groupby("arm", sort=False).agg(
        carried=("carry", "mean"), reloaded=("reset", "mean"),
        first_carry=("first_carry", "mean"), first_reset=("first_reset", "mean"),
        first10_delta=("first10_delta", "mean"), first50_delta=("first50_delta", "mean"))
    summary = summary.join(paired_stats(pairs, ["arm"]).set_index("arm")).reset_index()
    print(summary.to_string(index=False))
    atomic_csv(out / "matched_5990.csv", pairs)
    atomic_csv(out / "matched_5990_summary.csv", summary)
    atomic_csv(out / "windows.csv", pd.DataFrame(stats))
    atomic_csv(out / "display_points.csv", pd.concat(points, ignore_index=True))
    if full:
        base = pd.concat([pairs[pairs.seed.eq(SEED)], pd.DataFrame(later)]).sort_values(["arm","segment"])
        check(len(base) == 12, "later pairs")
        atomic_csv(OUT / "matched_later_42069.csv", base)
        atomic_csv(OUT / "fixed_starts_42069.csv", pd.concat(full_fixed, ignore_index=True))
        atomic_csv(OUT / "long_curves_42069.csv", pd.concat(curves, ignore_index=True))
        runs = pd.DataFrame(stats).query("seed == @SEED and mode == 'carry'")
        wide = runs.pivot(index="arm", columns="segment", values="score")
        wide["mean"] = wide.mean(axis=1)
        print(wide.to_string())
        atomic_csv(OUT / "long_windows_42069.csv", wide.reset_index())
        aligned, errors = compare_published(pd.concat(points,ignore_index=True),base)
        atomic_csv(OUT / "llm_vs_published_points.csv",aligned)
        atomic_csv(OUT / "llm_vs_published.csv",errors)
    atomic_json(out / "audit.json", dict(full=full, pairs=len(early)+len(later),
                first_block_unchanged=2*(len(early)+len(later)),
                same_parent_and_rng=len(early)+len(later),
                matched_5990_sha256=sha(out / "matched_5990.csv"),
                step4_archive_sha256=sha(MATRIX / "sources.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full", action="store_true", help="include all five segments for seed 42069")
    main(cli.parse_args().full)
