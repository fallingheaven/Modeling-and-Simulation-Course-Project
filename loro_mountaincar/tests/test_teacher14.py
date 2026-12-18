"""Training-free C14 checks. No 14B files or GPU model needed."""
import numpy as np
import pandas as pd
import pytest

from analyze_teacher14 import rates
from analyze_teacher14_actions import observations
from evaluate_teacher14 import paired
from prompt_pair import SEEDS
from teacher14_common import A_BASE, BASE, trained, trim_to_lengths
from train_teacher14 import configuration,events,start


def fake_data():
    x = np.arange(60,dtype=np.float32).reshape(30,2)
    return dict(episodes=np.repeat(np.arange(1,11),3),observations=x,next_observations=x+1,
                actions=np.tile(np.arange(3),10),rewards=-np.ones(30))


def test_equal_budget_subsets_have_all_ten_resets():
    d = fake_data()
    before = d["observations"].copy()
    lengths = [1,2,3,2,3,1,1,1,3,3]
    t = trim_to_lengths(d,lengths)
    assert t.episode_lengths == lengths
    assert t.transition_count == sum(lengths)
    np.testing.assert_array_equal(t.observations[np.cumsum([0]+lengths[:-1])],before[::3])
    np.testing.assert_array_equal(t.next_observations,t.observations+1)
    np.testing.assert_array_equal(d["observations"],before)
    np.testing.assert_array_equal(np.flatnonzero(t.terminals),np.cumsum(lengths)-1)


@pytest.mark.parametrize("lengths",[[2]*9,[2]*9+[0],[2]*9+[4]])
def test_invalid_prefix(lengths):
    with pytest.raises(RuntimeError):
        trim_to_lengths(fake_data(),lengths)


def test_first_snapshot_conditions_are_separate():
    vals = [-200.]*290
    assert events(vals)=={}
    vals.extend([-199.]+[-170.]*10)
    assert events(vals)=={"above_floor":291,"rolling_170":301}
    assert events(vals+[-100.]*10)==events(vals)


def test_old_A_cannot_be_refitted_and_extension_is_separate():
    for seed in SEEDS:
        assert trained("A",seed,"b290").is_relative_to(A_BASE)
        assert trained("A",seed,"b1000").is_relative_to(BASE)
        assert configuration("C",seed,290)["online_seed"]==seed+10000
        with pytest.raises(RuntimeError,match="never be retrained"):
            start("A",seed,290)


def test_panel_conditioning_uses_other_sampling_streams():
    # One state agreed in three out of five rounds and another only once.
    d = np.array([[0,2],[0,2],[0,1],[2,1],[2,0]])
    m = rates(d,0)
    assert m["with_motion"] == 4 and m["majority"]==1
    assert m["repeat_pairs"]==6 and m["conditional_pairs"]==16
    assert m["repeat_if_with_motion"]==6/16
    assert rates(np.full((5,4),2),0)["repeat_if_with_motion"] is None
    assert observations().shape == (200,2)


def test_pairing_retains_loss_and_ties():
    stats=[]
    for arm,vec in [("A",[1,2,3,4,5]),("C",[1,3,3,3,9])]:
        for s,x in zip(SEEDS,vec):
            stats.append(dict(arm=arm,seed=s,mean_return=x,gain_above_floor=x,last50=x,best10=x,
                         count_above_floor=x,goals_b290=x,fixed_return_b290=x))
    record=next(paired(pd.DataFrame(stats),290))
    assert record["wins"]==2 and record["ties"]==2 and record["losses"]==1
    assert record["mean_diff"]==.8 and record["delta_42072"]==-1
