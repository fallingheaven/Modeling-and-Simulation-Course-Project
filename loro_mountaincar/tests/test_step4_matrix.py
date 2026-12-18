"""Check experiment selection and paired statistics without training."""
import pandas as pd
from compare_step4_matrix import (RUNS, SEEDS, TIME, aggregate, locate, paired)
from run_step4_extension import JOBS, OUT, directory


def test_only_eleven_missing_jobs():
    paths = [locate(label, seed)[0] for label in RUNS for seed in SEEDS]
    assert len(set(paths)) == 25
    extension = {path for path in paths if path.parent == OUT}
    assert extension == {directory(*job) for job in JOBS}
    assert len(extension) == 11


def test_paired_censoring_and_direction():
    rows = []
    for label in RUNS:
        for seed in SEEDS:
            rows.append(dict(condition=label, seed=seed,
                             online_cumulative_return=10 if label == "LLM" else 5,
                             learning_curve_area=10, last_100_mean=-150, last_500_mean=-155,
                             fixed_start_successes=64, fixed_start_trials=64,
                             target_update_interval=200,
                             **{TIME: 5990 if seed == 42070 else None}))
    stats = pd.DataFrame(rows)
    deltas, pairs = paired(stats)
    assert pairs.iloc[0].wins == 5 and pairs.iloc[0].mean_delta == 5
    assert pairs.iloc[0].both_reached == 1
    assert deltas.time_to_170_delta.isna().sum() == 28
    row = aggregate(stats).iloc[0]
    assert row.reached_170 == 1 and row.median_if_reached == 5990
    assert row.successes == 320
