"""Matched training interaction counts, post hoc. Read the first five paired runs.

Count every archived demonstration transition once per student, even though
the original trajectories are shared. Only scores from online greedy rollouts
are used as outcomes. Neither evaluation steps nor inference time are charged.
"""
import argparse
from statistics import mean

from compare_improvements import export
from status_improvements import OUT, SEEDS, cases, read
from verify_improvements import check_case, csvrows, measure, require, sha

ARMS = ("Raw", "R", "RD", "RBC")
BUDGETS = (5000, 8000, 13000, 57000)
DEST = OUT / "archive32" / "budgets"


def compare():
    runs, anchors = {}, {}
    for phase, arm, seed, n, folder, test, _ in cases():
        if arm not in ARMS or seed not in SEEDS:
            continue
        anchor, _, y, tested = check_case(phase, arm, seed, n, folder, test, False)
        require(tested and anchors.setdefault(seed, anchor) == anchor, "unpaired online RNG")
        prefix = read(folder / "provenance.json")["initial_returns"]
        require(prefix == ([] if arm == "Raw" else [-100] * 30), "unexpected demonstration lengths")
        require((arm, seed) not in runs, "duplicate trial")
        runs[arm, seed] = (y, int(-sum(prefix)), sha(folder / "curve.csv"))
    require(len(runs) == len(ARMS) * len(SEEDS), "unavailable cases")
    detail, groups = [], []
    for budget in BUDGETS:
        for arm in ARMS:
            batch = []
            for seed in SEEDS:
                y, demos, source = runs[arm, seed]
                blocks, remainder = divmod(budget - demos, 200)
                require(remainder == 0 and 10 <= blocks <= len(y), "outside saved training")
                result = measure(y[:blocks])
                hit = result["rolling170"]
                batch.append(dict(budget=budget, arm=arm, seed=seed, demos=demos, blocks=blocks,
                                  online_steps=blocks*200, last10=result["last10"],
                                  early=result["early"], reached_threshold=int(hit is not None),
                                  first_block=hit, first_budget=demos+hit*200 if hit else None,
                                  curve_sha256=source))
            detail.extend(batch)
            hits = [r["first_budget"] for r in batch if r["reached_threshold"]]
            groups.append(dict(budget=budget, arm=arm, seeds=len(batch), blocks=blocks,
                               past_threshold=len(hits), min_budget=min(hits, default=None),
                               max_budget=max(hits, default=None), last10=mean(r["last10"] for r in batch),
                               last10_at_threshold=sum(r["last10"] >= -170 for r in batch)))
    return {"by_seed.csv": detail, "groups.csv": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tables = compare()
    if not args.verify:
        DEST.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not args.verify:
            export(DEST / name, table)
        expected = [{k: str(v) if v is not None else "" for k, v in r.items()} for r in table]
        require(expected == csvrows(DEST / name), "wrong budget table " + name)
    print("Validated 20 runs at 4 equal demonstration-plus-online budgets.")


if __name__ == "__main__":
    main()
