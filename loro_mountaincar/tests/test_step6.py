import numpy as np
import pandas as pd
import pytest

from audit_step6_cache import OUT, replay, score
from analyze_step7 import common_metrics, paired
from prepare_step6 import corpus_for
from run_step6_matrix import GRID, JOBS, REUSED, cell_dir
from run_step5_short import location
from run_step7_confirmation import (GRID as SELECTED, SEEDS, jobs as confirmation_jobs,
                                    path_for, reused)


def test_grid_excludes_reused_cell():
    assert len(GRID) == 14 and len(set(JOBS)) == 13 and REUSED not in JOBS
    for k in range(1,6):
        assert cell_dir(REUSED,k) == location("llm",42069,k)


def test_confirmation_separates_screening_and_existing_short_runs():
    selected = [(item,seed) for item in SELECTED for seed in SEEDS]
    new = [(item,seed) for item,seed in selected if not reused(item,seed)]
    assert len(selected) == 30 and len(new) == 22
    assert sum((300-item[1])*5 for item,seed in new) == 31250
    paths = [path_for(item,seed,k) for item,seed in selected for k in range(1,6)]
    assert len(set(paths)) == 150
    queue = {job[-1] for job in confirmation_jobs()}
    assert len(queue) == 22 and queue == {path_for(item,seed,5) for item,seed in new}
    for seed in SEEDS:
        assert path_for(REUSED,seed,1) == location("llm",seed,1)
    for item in SELECTED:
        if item[0] == "7b":
            assert path_for(item,42069,2) == cell_dir(item,2)


def test_cache_score_keeps_online_lengths_separate():
    table = {f"pretrain_32b_1000_{i}":[-200.]*5980 for i in range(5)}
    rows,frames = score(table,"32b",20,1000,[-100.]*20,pd.DataFrame(dict(length=[100]*20)))
    assert len(rows) == len(frames) == 5
    assert all(r["score"] == -58000 and r["common_270"] == -54000 for r in rows)
    assert rows[4]["history"] == 4*5980


def test_confirmation_horizons_and_nonhit_are_distinct():
    pieces = [np.full(290,-200.) for _ in range(5)]
    pieces[0][270:] = -160
    pieces[4][-50:] = -100
    scores = common_metrics(pieces)
    assert scores["wait270"]==270 and not scores["ever270"]
    assert scores["hit1400"]==278 and scores["area1400"]==20*40
    assert scores["sum270"]==-54000 and scores["last100_at_1400"]==-200
    short = common_metrics([np.full(280,-200.)]*5)
    assert short["area1400"] == 0 and short["wait1400"]==1400 and not short["ever1400"]


def test_screening_seed_cannot_dominate_held_out_counts():
    sample=[]
    for seed in SEEDS:
        for name,n,step in SELECTED:
            gain=0
            if (name,n,step)==("7b",20,1000):
                gain=100 if seed==42069 else -2
            sample.append(dict(arm=f"{name}_{n}_{step}",seed=seed,score=-58000+gain,
                sum270=-53000+gain,sum1400=-250000+gain,wait270=260,wait1400=555,
                initial_success=0,final_success=0,successes=0))
    _,stats=paired(pd.DataFrame(sample))
    selected = stats[(stats.candidate=="7b_20_1000")&(stats.control=="7b_10_1000")&
                     (stats.metric=="delta")].set_index("subset")
    assert selected.at["all","mean"]==pytest.approx(18.4)
    assert selected.at["new","mean"]==-2 and selected.at["new","negative"]==4


def test_verified_7b_numeric_replay_matches_original():
    corpus,episodes,_ = replay("7b")
    assert corpus.episode_lengths == [200]*30
    assert episodes.truncated.all() and not episodes.reached.any()
    assert (episodes["right"].sum(),episodes["left"].sum()) == (5552,205)


@pytest.mark.skipif(not (OUT/"verified_32b.npz").exists(), reason="local audit outputs absent")
def test_length_control_preserves_identical_starts_and_horizons():
    small = corpus_for("7bcut",10)
    large = corpus_for("32b",10)
    assert small.episode_lengths == large.episode_lengths == [100]*10
    np.testing.assert_array_equal(small.observations[::100],large.observations[::100])
    np.testing.assert_array_equal(small.terminals,large.terminals)
    assert not np.array_equal(small.actions,large.actions)
