"""Recover fresh-start learning speed from the pinned public return arrays.

A pretraining condition has one fresh start, not five. Preserve the published
ordering. There is no seed pairing between different cache rows. No model calls.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_step5_cache import OUTPUT, cache
from audit_step6_cache import OUT as MATRIX, verified
from compare_step4_gpu import curve_metrics
from experiment_state import atomic_csv, atomic_json
from run_step5_boundary import check, sha
from step5_metrics import valid_rewards

OUT = OUTPUT / "fresh"
MAIN = "pretrain_7b_3000"


def parse_arrays(table, n):
    """The zero-based suffix encodes a segment, not an independent seed."""
    rows = []
    expected = {f"pretrain_{s}_{p}" for s in ("7b", "32b") for p in (1000, 3000)}
    expected.update({"online", "finetune_7b", "finetune_32b"})
    check(set(table) == {f"{k}_{i}" for k in expected for i in range(5)}, "cache keys")
    for label in sorted(expected):
        shared = label.startswith("pretrain_")
        length = 6000 - n if shared else 6000
        for i in range(5):
            key = f"{label}_{i}"
            y = valid_rewards(table[key], length)
            row = dict(episodes=n, label=label, key=key, segment=i+1,
                       history=i*length if shared else 0, raw_length=length)
            for h in (270, 290, 1000, 2500, 5970):
                row[f"sum{h}"] = y[:h].sum()
            # sumN always means the common length within a file (6000 - n).
            row["sumN"] = y[:6000-n].sum()
            row["score"] = (y[:300].sum() if label=="online" else
                            (-100 if "32b" in label else -200)*n + y[:300-n].sum())
            rows.append(dict(**row, **curve_metrics(y[:6000-n])))
    return pd.DataFrame(rows)


def verify_scores(rows):
    paper = pd.read_csv(OUTPUT / "paper_rounds.csv")
    paper = paper[paper.condition.isin(["llm","mix","online"])]
    exact = rows[rows.episodes == 10].merge(paper,on="key",validate="1:1")
    check(len(exact)==15, "Figure 3 size")
    for a,b in (("score_x","score_y"),("segment","round"),("history","prior_online_blocks"),
                ("first_improved_online_block","first_better_raw")):
        np.testing.assert_array_equal(exact[a],exact[b])
    matrix = pd.read_csv(MATRIX / "windows.csv")
    matrix["label"] = "pretrain_" + matrix["size"] + "_" + matrix.steps.astype(str)
    both = matrix.merge(rows,on=["episodes","label","segment"],validate="1:1")
    check(len(both)==60, "matrix size")
    for a,b in (("score_x","score_y"),("history_x","history_y"),("common_270","sum270"),
                ("first_improved_online_block","first_better")):
        np.testing.assert_array_equal(both[a],both[b])


def contrast(fresh, others):
    """Descriptive raw ranks, no matched test. Non-hitters are censored."""
    threshold = "first_10avg_ge_-170"
    check(len(others)==5 and others.history.eq(0).all(), "need five fresh baseline rows")
    hit = fresh[threshold]
    return dict(episodes=fresh.episodes, label=fresh.label, baseline=others.label.iloc[0],
                budget=fresh.online_blocks, fresh_total=fresh.sumN, baseline_mean=others.sumN.mean(),
                better_than=int((fresh.sumN>others.sumN).sum()), tied=int((fresh.sumN==others.sumN).sum()),
                first170=hit, baseline_hits=int(others[threshold].notna().sum()),
                baseline_earlier=int((others[threshold]<hit).sum()) if pd.notna(hit) else None,
                baseline_faster_than_nonhit=int(others[threshold].notna().sum()) if pd.isna(hit) else None,
                delta270=fresh.sum270-others.sum270.mean(), delta1000=fresh.sum1000-others.sum1000.mean(),
                deltaN=fresh.sumN-others.sumN.mean())


def decompose(shared, fresh):
    """Identity: displayed difference = first-row difference + change in average."""
    check(len(shared)==5 and list(shared.segment)==[1,2,3,4,5] and shared.history.eq(0).sum()==1,
          "expected ordered segments of one model")
    check(len(fresh)==5 and fresh.history.eq(0).all(), "expected fresh controls")
    data = []
    for metric in ("score","sum290","sum1000","sum2500","sumN"):
        a, b = shared[metric], fresh[metric]
        lift = (a.iloc[1:]-a.iloc[0]).sum()/5
        gap = a.mean()-b.mean()
        diff = a.iloc[0]-b.mean()
        np.testing.assert_allclose(gap,diff+lift,rtol=0,atol=1e-9)
        data.append(dict(metric=metric,control=fresh.label.iloc[0],first=a.iloc[0],
                         later_mean=a.iloc[1:].mean(),all_mean=a.mean(),baseline_mean=b.mean(),
                         first_gap=diff,change_from_including_later=lift,five_row_gap=gap))
    return data


def main():
    data, sources = [], {}
    for n in (10,20,30):
        raw, sources[n] = verified(n)
        data.append(parse_arrays(cache(raw),n))
    rows = pd.concat(data,ignore_index=True)
    verify_scores(rows)
    contrasts, split = [], []
    for n, table in rows.groupby("episodes"):
        trained = table[table.label.str.startswith("pretrain_")]
        for _, r in trained[trained.history.eq(0)].iterrows():
            for label in ("online","finetune_"+r.label.split("_")[1]):
                group = table[table.label.eq(label)]
                contrasts.append(contrast(r,group))
                if n==10 and r.label==MAIN:
                    split.extend(decompose(trained[trained.label.eq(MAIN)],group))
    comparison = pd.DataFrame(contrasts)
    detail = pd.DataFrame(split)
    check(len(rows)==105 and len(comparison)==24 and len(detail)==10, "missing data")
    OUT.mkdir(parents=True,exist_ok=True)
    for name,df in dict(raw=rows,comparisons=comparison,figure3=detail).items():
        atomic_csv(OUT / f"{name}.csv",df)
    atomic_json(OUT / "audit.json",dict(sources=sources, script=sha(Path(__file__)),
                verified_paper_rows=15,verified_matrix_rows=60,raw_rows=len(rows),
                main_first_rows=1,fresh_rows_per_baseline=5))
    print(detail.round(1).to_string(index=False))
    print(comparison[comparison.baseline!="online"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
