"""Reanalyse archived first segments on a common online-only axis; no fitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step5_controls import OLD, aggregate, score
from compare_step4_gpu import CONTROL, RESULTS
from experiment_state import atomic_csv
from run_step5_boundary import BLOCKS, MATRIX, ROOT, SEED, SEEDS, check, read, sha
from run_step5_controls import INTERVAL, folder
from step5_metrics import SUMMARY, paired_stats, valid_rewards

OUT = SUMMARY / "speed"
HORIZONS = (290, 1000, 2500, BLOCKS)
TARGETS = ((10, -190), (10, -170), (50, -150))


def attainment(full):
    """Describe which pairs contribute to the gap, retaining every seed in the denominator."""
    rows, totals = [], []
    groups = {k: v.set_index("seed").sort_index() for k, v in full.groupby("arm")}
    for arm, table in groups.items():
        check(list(table.index) == sorted(SEEDS) and table.horizon.eq(BLOCKS).all(),
              f"expected one complete first segment per seed in {arm}")
    comparisons = [("llm", key) for key in groups if key != "llm" and not key.endswith("_standard")]
    if "llm_standard" in groups:
        comparisons.append(("llm_standard", "random_standard"))
    for candidate, control in comparisons:
        left, right = groups[candidate], groups[control]
        delta = left.online_cumulative_return - right.online_cumulative_return
        for window, threshold in TARGETS:
            column = f"first_{window}avg_ge_{threshold}"
            a, b = left[column], right[column]
            both = a.notna() & b.notna()
            masks = dict(both=both, only_candidate=a.notna() & b.isna(),
                         only_control=a.isna() & b.notna(), neither=a.isna() & b.isna())
            tags = dict(candidate=candidate, control=control, window=window, threshold=threshold)
            detail = pd.DataFrame(dict(candidate_first=a, control_first=b, delta=delta))
            total = dict(**tags, pairs=len(delta), mean_delta=delta.mean(), sd_delta=delta.std(),
                         both_candidate_earlier=int((a[both] < b[both]).sum()),
                         both_tied=int((a[both] == b[both]).sum()),
                         both_control_earlier=int((a[both] > b[both]).sum()))
            for key, mask in masks.items():
                detail.loc[mask, "attainment"] = key
                total[key] = int(mask.sum())
                total[key + "_contribution"] = delta[mask].sum() / len(delta)
            check(sum(total[k] for k in masks) == len(delta), "pair count")
            np.testing.assert_allclose(sum(total[k + "_contribution"] for k in masks),
                                       total["mean_delta"], rtol=0, atol=1e-8)
            rows.append(detail.reset_index().assign(**tags))
            totals.append(total)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(totals)


def candidates(seed, with_interval):
    ref = read(MATRIX / "sources.json")
    for key, label in OLD.items():
        row = ref[f"{label}/{seed}"]
        path = ROOT / row["directory"] / "curve_points.csv"
        check(sha(path) == row["curve_sha256"], "archived curve")
        df = pd.read_csv(path)
        yield key, 1000 if key.endswith("1000") else 200, df[df.phase.eq("online")].reward.to_numpy()[:BLOCKS]
    for key in ("llm","random"):
        parent = CONTROL if seed == SEED else RESULTS / "gpu_transition_ablation_controlled_5seed"
        path = parent / f"{key}_standard__seed{seed}"
        meta = read(path / "metadata.json")
        check(meta["fingerprint"]["transition_format"] == "standard" and meta["config"]["seed"] == seed,
              "standard identity")
        y = pd.read_csv(path / "online_scores.csv").reward.to_numpy()
        check(meta["online_cumulative_return"] == y.sum() and len(y)==BLOCKS, "standard curve")
        yield key+"_standard",200,y
    if with_interval:
        for key in INTERVAL:
            path = folder(key,seed)
            state = read(path / "progress.json")
            check(state["status"]=="complete" and state["curve_sha256"]==sha(path/"online_scores.csv"),
                  "interval curve")
            yield key,200,pd.read_csv(path/"online_scores.csv").reward.to_numpy()


def main(with_interval):
    OUT.mkdir(exist_ok=True,parents=True)
    rows, segments, pairs, curves = [], [], [], []
    for seed in SEEDS:
        data = list(candidates(seed,with_interval))
        reference = dict((arm,y) for arm,_,y in data)["llm"]
        for arm,interval,y in data:
            valid_rewards(y,BLOCKS)
            t = pd.Series(y).rolling(10).mean().to_numpy()
            curves.append(pd.DataFrame(dict(arm=arm,seed=seed,block=np.arange(1,BLOCKS+1),
                area=np.cumsum(y+200),reached=np.maximum.accumulate(t>=-170),meets=t>=-170)))
            previous = 0
            for h in HORIZONS:
                metrics = score(arm,seed,y,interval,h)
                rows.append(metrics)
                piece = y[previous:h]
                segments.append(dict(arm=arm,interval=interval,seed=seed,start=previous+1,end=h,
                    mean=piece.mean(),improved=np.sum(piece>-200),area=(piece+200).sum(),
                    met170=np.mean(t[previous:h]>=-170)))
                if arm!="llm":
                    pairs.append(dict(control=arm,seed=seed,horizon=h,same_interval=interval==200,
                        delta=reference[:h].sum()-y[:h].sum(),
                        segment_delta=reference[previous:h].sum()-piece.sum()))
                previous = h
    df = pd.DataFrame(rows)
    totals = aggregate(df).drop(columns=["evaluated_models","total_success","full_success"])
    pair = pd.DataFrame(pairs)
    table = pd.DataFrame(segments)
    ranges = table.groupby(["arm","start","end"],sort=False).agg(
        reward=("mean","mean"),sd=("mean","std"),area=("area","mean"),fraction_170=("met170","mean")).reset_index()
    by_block = pd.concat(curves).groupby(["arm","block"],sort=False).agg(
        mean_area=("area","mean"),sd_area=("area","std"),reached=("reached","sum"),current=("meets","sum"))
    pair_sum = paired_stats(pair,["control","horizon"])
    details, contributions = attainment(df[df.horizon == BLOCKS])
    for name,frame in dict(by_seed=df,summary=totals,intervals_by_seed=table,intervals=ranges,
                           paired=pair,paired_summary=pair_sum,by_block=by_block.reset_index(),
                           attainment_by_seed=details,attainment_summary=contributions).items():
        atomic_csv(OUT / f"{name}.csv",frame)
    print(totals[["arm","horizon","avg_reward","reached_170","restricted170"]].round(3).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--interval",action="store_true")
    main(cli.parse_args().interval)
