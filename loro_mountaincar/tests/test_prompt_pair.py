"""Fast, training-free tests for the prompt comparison."""
import numpy as np
import pytest

from analyze_prompt_runs import score_labels, summarize
from check_prompt_overlap import state_overlap
from probe_prompt_transfer import same_state
from prompt_pair import (HINT, PROMPTS, corpus, original_starts, pack, parse,
                         prompt, reset, validate)


def test_only_one_sentence_changes():
    assert PROMPTS["A"].count(HINT) == 0
    assert PROMPTS["B"].count(HINT) == 1
    assert PROMPTS["B"].replace(" "+HINT, "") == PROMPTS["A"]
    for obs in ([0.03, -0.01], [-0.541, 0], [-0.3, 0.045]):
        assert prompt("A",obs)[1] == prompt("B",obs)[1]
    assert "right.Ensure" in PROMPTS["A"]
    assert "0.000 towards the left" in prompt("A",[-0.54, 0])[1]["content"]


def test_author_fallback_and_prompt_digit_are_accounted_for():
    assert parse("0.000 left. Action 3", "Action 3") == (2, False, False, False)
    assert parse("0.000 right", "right") == (1, True, True, True)
    assert parse("0.001 right", "right") == (0, False, True, True)
    assert parse("1 then 0 left", "0 left") == (1, True, True, False)
    assert parse("3[/INST] left", "left") == (1, True, True, True)


def test_rollout_integrity_and_boundary_flags():
    starts = original_starts()
    transitions = []
    for ep in [1, 2]:
        env, s = reset(ep)
        try:
            np.testing.assert_array_equal(s,starts[ep-1])
            for _ in range(200):
                a = 2 if ep == 1 or s[1]>=0 else 0
                nxt, reward, end, cut, _ = env.step(a)
                transitions.append(dict(x=s[0],v=s[1],action=a,x_next=nxt[0],v_next=nxt[1],
                                        episode=ep,reward=reward,terminated=end,truncated=cut))
                s = nxt
                if end or cut:
                    break
        finally:
            env.close()
    d = pack(transitions)
    lengths = validate(d, [1,2])
    assert lengths[0] == 200 and lengths[1] < 200
    assert d["truncated"][199] and d["terminated"][-1]
    assert corpus(d).episode_lengths == lengths
    d["actions"][0] = 0
    with pytest.raises(AssertionError):
        validate(d, [1,2])


def test_always_right_can_have_high_agreement_without_switching():
    metrics = score_labels(np.array([0,1]+[2]*98), np.array([2]*100))
    assert metrics["agreement"] == .98 and metrics["left_recall"] == 0
    assert metrics["balanced_lr"] == .5 and metrics["true0_pred2"] == 1


def test_online_threshold_and_floor():
    values = np.array([-200]*3 + [-170]*10, dtype=float)
    assert summarize(values)["hit_170"] == 13
    assert summarize(values)["first_above_floor"] == 4
    assert summarize(-200*np.ones(290))["hit_170"] is None
    assert summarize(-200*np.ones(290))["gain_above_floor"] == 0


def test_tiny_gain_is_not_treated_as_an_all_floor_result():
    returns = np.full(290,-200.)
    returns[266] = -199
    metrics = summarize(returns)
    assert metrics["first_above_floor"] == 267
    assert metrics["gain_above_floor"] == 1
    assert metrics["hit_170"] is None


def test_shared_state_switches_partition_only_teacher_changes():
    a = np.array([0,0,2,0,2,1])
    b = np.array([2,2,0,2,2,1])
    student_a = np.array([0,2,0,1,0,1])
    student_b = np.array([2,0,0,0,2,1])
    assert same_state(a,b,student_a,student_b) == dict(
        n=6,teacher_changes=4,both_follow=1,reverse=1,students_same=1,
        other_switch=1,different_despite_teacher_tie=1)
    with pytest.raises(RuntimeError):
        same_state(a,b,student_a,student_b[1:])


def test_prompt_overlap_is_not_exact_state_overlap():
    train = np.array([[-.50012,.00012]])
    held = np.array([[-.50014,.00014],[-.50014,-.00014],[-.50012,.00012]])
    for arm in ("A","B"):
        counts,fresh = state_overlap(arm,train,held)
        assert counts["same_raw"] == 1 and counts["same_text"] == 2
        np.testing.assert_array_equal(fresh,[False,True,False])
