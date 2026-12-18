"""Fast checks on the scoring, intervention definitions and frozen diagnostics."""
import copy
import json
import pickle

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch
import compare_gpu_llm_random_seeds as legacy

from analyze_step5_controls import aggregate, score
from analyze_step5_short import round_pairs
from analyze_step5_values import observed_return
from audit_step5_cache import cache
from audit_step5_fifo import interaction, retained, writer_check
from audit_step5_fresh import contrast, decompose
from audit_step5_replay import expected_step
from launch_step5 import jobs
from probe_step5_transfer import comparisons, SOURCES as TRANSFER_SOURCES
from probe_step5_mix import comparison as mix_comparison, ARMS as MIX_ARMS, EXTRA as MIX_EXTRA, TIMES
from queue_step5_controls import make_jobs
from queue_step56 import lane
from run_step5_boundary import SEED, SEEDS, new_buffer
from run_step5_actions import jobs as action_jobs, replay_actions
from run_step5_mix_sources import jobs as mix_jobs
from run_step5_short import collect_capped
from step5_metrics import (display, equal_nested, matched_pair, paired_stats,
                           summary_window, valid_rewards)
from step5_probes import Probes, make_bank, reference_rollout
from step5_learning_speed import BLOCKS, TARGETS, attainment
from train import ExperimentConfig
from verify_step567 import expected, snapshots


def test_pinned_cache_rejects_executables_and_extra_bytes():
    b = pickle.dumps({"curve":[-200.,-190.,-180.],"other":[-200.,-200.]},protocol=4)
    assert cache(b)["curve"][2] == -180
    with pytest.raises(ValueError):
        cache(pickle.dumps(sum))
    with pytest.raises(ValueError,match="Trailing"):
        cache(b+b)


@pytest.mark.parametrize("k", [0,10,20,30])
def test_display_never_counts_a_hidden_point(k):
    prefix = [-100.]*k
    data = np.r_[np.full(300-k,-200.),-1.]
    shown = display(prefix,data)
    assert len(shown) == 300
    assert shown.sum() == -60000+100*k
    assert (shown[k:] == -200).all()
    with pytest.raises(ValueError):
        display(prefix,data[:-2])


def test_online_and_display_budget_are_distinct():
    data = [-200.]*290+[-99.]*10
    assert summary_window([],data)["score"] == -58990
    assert summary_window([-200.]*10,data)["score"] == -60000
    assert summary_window([],data)["online290"] == -58000
    for invalid in [[-201.], [0.], [-1.5], [np.nan]]:
        with pytest.raises(ValueError):
            valid_rewards(invalid,1)


@pytest.mark.parametrize("start", [1, 11])
def test_legacy_report_validates_offline_budget_and_both_numberings(tmp_path, monkeypatch, start):
    monkeypatch.setattr(legacy, "run_path", lambda *_: tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/round_01.d3").touch()
    cfg = dict(method="loro", seed=42069, episodes=6000, pretrain_steps=3000, pretrain_episodes=10)
    meta = dict(config=cfg, status="complete", resolved_device="cuda:0")
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    f = pd.DataFrame(dict(method="loro", seed=42069, reward=-200,
                          phase=["llm"]*10+["online"]*5990,
                          episode=[*range(1,11), *range(start,start+5990)]))
    f.to_csv(tmp_path / "curve_points.csv", index=False)
    _, curve, online, _ = legacy.read_run("llm_pretrain", "loro", "llm", 42069)
    assert len(curve) == 6000 and len(online) == 5990
    with pytest.raises(ValueError, match="wrong prefix"):
        legacy.read_run("llm_pretrain", "loro", "random-pretrain", 42069)
    cfg["pretrain_steps"] = 6000
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="budget"):
        legacy.read_run("llm_pretrain", "loro", "llm", 42069)


def test_attainment_keeps_misses_and_actual_last_block_distinct():
    pairs = []
    cases = [(BLOCKS, None), (11, 12), (None, None), (None, BLOCKS), (BLOCKS, BLOCKS)]
    for i, (seed, times) in enumerate(zip(SEEDS, cases)):
        for arm, t in zip(("llm", "random"), times):
            pairs.append(dict(arm=arm, seed=seed, horizon=BLOCKS,
                              online_cumulative_return=-10000 + (10*i if arm == "llm" else 0),
                              **{f"first_{w}avg_ge_{v}": t for w,v in TARGETS}))
    per_seed, table = attainment(pd.DataFrame(pairs))
    assert len(per_seed) == 5 * len(TARGETS)
    assert table.both.eq(2).all() and table.both_tied.eq(1).all()
    assert table.both_candidate_earlier.eq(1).all() and table.both_control_earlier.eq(0).all()
    assert table.only_candidate.eq(1).all() and table.only_control.eq(1).all()
    assert table.neither.eq(1).all() and table.mean_delta.eq(20).all()
    assert table.both_contribution.eq(10).all() and table.neither_contribution.eq(4).all()
    assert table.only_control_contribution.eq(6).all()
    with pytest.raises(ValueError, match="one complete"):
        attainment(pd.DataFrame(pairs[:-1]))


def test_fifo_bounds_include_actual_writer_and_one_step_tail():
    assert retained(490) == (2000, 2000)
    assert retained(491) == (1800, 2000)
    assert retained(500) == (0, 500)
    assert retained(502) == (0, 102)
    assert retained(503) == (0, 0)
    d = writer_check()
    assert d[d.block.eq(500)].set_index("writer_case").observed.to_dict() == {
        "terminal": 0, "pending": 1, "timeout": 500
    }
    assert d[d.block.eq(503)].observed.eq(0).all()


def test_interval_interaction_is_paired_on_seed_and_budget():
    raw = pd.DataFrame([
        dict(arm=key, seed=seed, horizon=1000, mean=-200 + i * (seed - 42068))
        for seed in SEEDS for key, i in zip(
            ("mix200", "mix1000", "online200", "online1000"), (10, 4, 5, 3))
    ])
    result = interaction(raw.sample(frac=1, random_state=23))
    assert result.interaction.tolist() == [4, 8, 12, 16, 20]
    with pytest.raises(ValueError, match="four complete"):
        interaction(raw.iloc[:-1])


@pytest.mark.parametrize("long", [True,False])
def test_matched_pair_requires_both_rng_snapshots_and_empty_fifo(long):
    fp = dict(initial_sha256="A",parent_sha256="B")
    a = dict(config=dict(arm="llm",seed=SEED,mode="carry" if long else "main",segment=2),
             start_step=61000,initial_returns=[-200.]*10,buffer_count=0,fingerprint=fp)
    keys = ("initial_rng_sha256","ready_rng_sha256") if long else ("start_rng","ready_rng")
    a[keys[0]],a[keys[1]] = "start","ready"
    b = copy.deepcopy(a)
    b["config"]["mode"] = "reset"
    b["start_step"] = 3000
    assert matched_pair(a,b,long)["prior_history"] == (5990 if long else 290)
    for key in [*keys,"buffer_count","fingerprint","initial_returns"]:
        with pytest.raises(ValueError):
            matched_pair(a,dict(b,**{key:1}),long)


def test_changes_in_optimizer_are_detectable():
    a = {"optim": {"state": {0: {"step":torch.tensor(3000.)}}}}
    b = copy.deepcopy(a)
    assert equal_nested(a,b)
    b["optim"]["state"][0]["step"] += 1
    assert not equal_nested(a,b)


def test_restricted_timing_retains_censored_seeds():
    rows = [score("example",seed,[-200.]*290 if seed != SEED else [-140.]*290,
                  200,290) for seed in SEEDS]
    stats = aggregate(pd.DataFrame(rows)).iloc[0]
    assert stats.reached_170 == 1
    assert stats.restricted170 == (10+4*290)/5
    assert np.isnan(stats.total_success)
    deltas = pd.DataFrame(dict(arm="x",seed=SEEDS,delta=[-3,1,3,3,0]))
    grouped = paired_stats(deltas,["arm"]).iloc[0]
    assert (grouped.wins,grouped.losses,grouped.ties) == (3,1,1)


def test_fresh_starts_are_separate_from_later_segments():
    shared = pd.DataFrame(dict(segment=range(1,6),history=np.arange(5)*5990))
    controls = pd.DataFrame(dict(segment=range(1,6),history=[0]*5,label="online"))
    for m in ("score","sum290","sum1000","sum2500","sumN"):
        shared[m] = [-100.,-50.,-50.,-50.,-50.]
        controls[m] = [-70.]*5
    result = decompose(shared,controls)[0]
    assert (result["first_gap"],result["change_from_including_later"],result["five_row_gap"]) == (-30,40,10)
    with pytest.raises((RuntimeError,ValueError,AssertionError)):
        decompose(shared,controls.assign(history=[0,5990,0,0,0]))
    controls["first_10avg_ge_-170"] = [50,10,np.nan,10,20]
    controls["sum270"] = -100
    fresh = shared.assign(sum270=-100,episodes=10,label="llm",online_blocks=5990).iloc[0].copy()
    fresh["first_10avg_ge_-170"] = 50
    assert contrast(fresh,controls)["baseline_earlier"] == 3
    fresh["first_10avg_ge_-170"] = np.nan
    stats = contrast(fresh,controls)
    assert stats["baseline_earlier"] is None and stats["baseline_faster_than_nonhit"] == 4


def test_scheduler_has_no_duplicate_output_paths():
    small = list(make_jobs("short"))
    later = lane("b")
    all_jobs = [*jobs("windows"),*small,*lane("a"),*later,*lane("extra")]
    paths = [str(x[2]) for x in all_jobs]
    assert len(paths) == len(set(paths))
    assert [len(jobs("windows")),len(small),len(lane("a")),len(later)] == [27,19,30,37]
    assert not any("7b_10_3000" in path for path in paths)


def test_verifier_counts_new_paths_only():
    entries = list(expected())
    assert len(entries)==len({j[1] for j in entries})==478
    assert sum(j[6] for j in entries)==302070
    files = [p for job in entries for p in snapshots(job)]
    assert len(files)==len(set(files))==3741
    assert sum(p.name=="b0.d3" for p in files)==478-48
    assert {job[-1] for job in mix_jobs()}=={j[1] for j in entries if j[0]=="mix_sources"}
    assert {job[-1] for job in action_jobs()}=={j[1] for j in entries if j[0]=="mix_actions"}
    assert {job[-1] for job in lane("a")} | {job[-1] for job in make_jobs("tune")} == {
        j[1] for j in entries if j[0]=="controls"}


def test_preserved_action_counts_do_not_preserve_states():
    from run_step5_actions import ROOT, OFFICIAL_DATA
    if not (ROOT / OFFICIAL_DATA).is_file():
        pytest.skip("requires the local Qwen corpus")
    _, ref, a = replay_actions("llm")
    _, shuffled, b = replay_actions("permuted")
    _, constant, c = replay_actions("right")
    assert len({a,b,c}) == 3 and replay_actions("permuted")[2] == b
    np.testing.assert_array_equal(np.sort(ref.actions.reshape(10,200),axis=1),
                                  np.sort(shuffled.actions.reshape(10,200),axis=1))
    assert (constant.actions == 2).all()
    for corpus in (shuffled,constant):
        assert corpus.episode_lengths == [200] * 10
        np.testing.assert_array_equal(corpus.observations[::200],ref.observations[::200])
        assert not np.array_equal(corpus.next_observations,ref.next_observations)
        states,goals = expected_step(corpus.observations,corpus.actions)
        assert not goals.any()
        np.testing.assert_allclose(states,corpus.next_observations,atol=2e-7,rtol=0)


def test_round_pairs_separate_prefix_from_equal_online_budget():
    frame=pd.DataFrame([
        dict(arm=arm,segment=k,seed=SEED,online_seed=SEED+10000,mode="main",
             score=-60000+(k if arm=="llm" else 2),online290=-58000+(k if arm=="llm" else 0))
        for arm in ["llm","online"] for k in range(5,0,-1)])
    reset=frame.iloc[[0]].assign(mode="reset",score=-43000)
    details,summary=round_pairs(pd.concat([frame,reset]))
    assert len(details)==5 and len(summary)==1
    r=summary.iloc[0]
    assert (r.wins,r.ties,r.losses,r["first"],r["mean"],r.online290)==(3,1,1,-1,1,3)
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        round_pairs(frame.iloc[:-1])


def test_mix_probe_counts_training_seeds_and_requires_identical_initial_scores():
    frame=pd.DataFrame([
        dict(arm=arm,seed=s,block=t,r2_swing_steps=.8+.05*(arm=="mix200" and t>0),
             r2_velocity=1.,r2_energy=.95,r2_coast_dx30=.95,align_balanced=.4,
             action_concentration=.5,maxq_mean=-1.)
        for s in SEEDS for arm in (*MIX_ARMS,*MIX_EXTRA) for t in TIMES])
    _,_,stats=mix_comparison(frame)
    assert stats[stats.block==0].ties.eq(5).all()
    assert stats[stats.block>0].wins.eq(5).all()
    frame.loc[0,"r2_swing_steps"]=.7
    with pytest.raises(AssertionError):
        mix_comparison(frame)


def test_representation_level_and_change_are_distinct():
    rows = [dict(arm=arm,seed=seed,block=block,r2_swing_steps=(
        .6+.1*(block>0) if arm=="tune_llm" else .8))
        for arm in TRANSFER_SOURCES for seed in SEEDS for block in [0,290]]
    frame = pd.DataFrame(rows)
    _,pairs,levels,changes = comparisons(frame)
    def chosen(df):
        return df[(df.candidate=="tune_llm")&(df.control=="online200")&(df.block==290)]
    assert chosen(levels).losses.item() == len(SEEDS)
    assert chosen(changes).wins.item() == len(SEEDS)
    assert chosen(pairs).delta.mean() == pytest.approx(-.1)
    assert chosen(pairs).delta_change.mean() == pytest.approx(.1)
    with pytest.raises(ValueError):
        comparisons(frame.drop(index=0))


def test_public_environment_matches_reference_targets():
    env = gym.make("MountainCar-v0")
    try:
        for x,v in [(-.55,.0),(-.7,-.03),(-1.19,-.03),(.49,.04),(-.1,.015)]:
            for coast,limit in [(True,30),(False,200)]:
                env.reset(seed=89)
                env.unwrapped.state = np.array([x,v])
                for t in range(1,limit+1):
                    pos,speed = env.unwrapped.state
                    action = 1 if coast else (2 if speed>=0 else 0)
                    expected,goal = expected_step(np.asarray([[pos,speed]]),np.array([action]))
                    _,r,done,trunc,_ = env.step(action)
                    assert r == -1 and done == goal[0]
                    np.testing.assert_allclose(expected[0],env.unwrapped.state,atol=1e-12)
                    if done or trunc:
                        break
                last,duration = reference_rollout(np.array([[x,v]]),limit,coast)
                assert duration.item() == t
                assert last.item() == pytest.approx(env.unwrapped.state[0])
    finally:
        env.close()


def test_episode_split_and_probe_scaling_do_not_leak(monkeypatch):
    import step5_probes
    # Linear algebra only, no DDQN initialization or training.
    monkeypatch.setattr(step5_probes,"DEVICE","cpu")
    frame = make_bank()
    assert frame.groupby("episode_seed").split.nunique().max() == 1
    assert frame.groupby("split").episode_seed.nunique().to_dict() == dict(train=128,valid=48,test=80)
    p = Probes(frame)
    before = p.ridge(p.states)
    assert before["r2_velocity"] > .999999
    assert before["direction_balanced"] == 1.
    # Invert the held-out labels without eliminating either velocity sign.
    p.targets[p.test] *= -1.
    after = p.ridge(p.states)
    assert all(before[key] == after[key] for key in before if key.startswith("lambda_"))
    assert after["r2_velocity"] < 0.
    assert after["direction_balanced"] == 0.
    assert all(np.isfinite(value) for value in after.values())


def test_random_prefix_honors_maximum_even_if_gym_allows_more():
    cfg = ExperimentConfig(pretrain_episodes=3,max_episode_len=17)
    env = gym.make(cfg.env_id)
    try:
        env.reset(seed=99)
        env.action_space.seed(99)
        raw,prefix = collect_capped(env,cfg)
        assert prefix == [-17.]*3
        assert np.flatnonzero(raw["terminals"]).tolist() == [16,33,50]
    finally:
        env.close()


def test_discounted_return_is_not_undiscounted_episode_score():
    np.testing.assert_allclose(observed_return([-1.,-2.,-200.]),
                               [-1.,-1.99,-sum(.99**i for i in range(200))])


def test_d3rlpy_261_single_observation_boundary_reproduction():
    import d3rlpy
    if d3rlpy.__version__ != "2.6.1":
        pytest.skip("specific to the project environment")
    env = gym.make("MountainCar-v0")
    try:
        b = new_buffer(env,ExperimentConfig())
        state,_ = env.reset(seed=42)
        b.append(state,0,-1.)
        b.clip_episode(False)
        next_start,_ = env.reset()
        b.append(next_start,2,-1.)
        assert b.transition_count == 1
        t = b.transition_picker(*b.buffer[0])
        np.testing.assert_array_equal(t.observation,state)
        np.testing.assert_array_equal(t.next_observation,next_start)
        assert not np.allclose(expected_step(state[None],np.array([0]))[0],t.next_observation)
    finally:
        env.close()
