"""Regression checks for the optimizer comparison. No GPU training or prediction."""
import csv
import gzip
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mechanism_metrics as m
import replay_mechanism as replay
import summarize_mechanism as study
from reset_adam import cases,paths,validate
from probe_policy_direction import bank,scores
from verify_improvements import measure


def sample(block=10):
    return replay.load_track(replay.track_path("keep","RBC",42069,block))


class TrajectoryTests(unittest.TestCase):
    def test_neutral_does_not_count_as_a_reversal(self):
        signs=np.array([[0,-1,0,-1,1,0,1,-1,0],[0]*9,[1,0,0,0,0,-1,0,0,1],[1]*9])
        np.testing.assert_array_equal(m.switches(signs),[2,0,2,0])

    def test_independent_position_and_velocity(self):
        t=sample()
        self.assertEqual(m.check_physics(t),t["steps"].sum())
        self.assertEqual(t["steps"][0],125)
        t["states"][0,64,0]+=.0001
        with self.assertRaises(AssertionError):
            m.check_physics(t)

    def test_no_ignored_truncation(self):
        t=sample(0)
        t["success"][0]=True
        with self.assertRaises(AssertionError):
            m.check_physics(t)

    def test_early_finish_excludes_padding(self):
        t=sample(20)
        e=m.observations(t)
        i=np.argmin(t["steps"])
        self.assertLess(t["steps"][i],m.EARLY)
        self.assertEqual(e["t100"][i],t["steps"][i])
        self.assertEqual(e["x_end"][i],t["states"][i,t["steps"][i],0])
        self.assertTrue(np.isfinite(e["delta_energy"]).all())
        self.assertTrue(np.isfinite(e["gain"]).all())
        np.testing.assert_array_equal(e["left"]+e["coast"]+e["right"],e["t100"])

    def test_action_direction_is_preactuation(self):
        t=sample(0)
        e=m.observations(t)
        self.assertEqual(e["only_left"][0],1)
        self.assertEqual(e["push_switch"][0],0)
        self.assertGreater(e["velocity_turn"][0],0)
        self.assertEqual(e["moving_left"][0]+e["moving_right"][0],99)
        for i in range(len(t["steps"])):
            p=min(100,t["steps"][i])
            left=sum(t["states"][i,j,1]<0 and t["actions"][i,j]==0 for j in range(p))
            self.assertEqual(e["left_when_left"][i],left)

    def test_forbidden_tail_actions(self):
        t=sample(20)
        t["actions"][0,-1]=1
        with self.assertRaises(ValueError):
            m.check_physics(t)

    def test_original_counts(self):
        p,expected,h=replay.recorded("keep","RBC",42069)
        t=sample()
        replay.check_record(t,expected[10])
        t["success"][0]=False
        with self.assertRaises((AssertionError,RuntimeError)):
            replay.check_record(t,expected[10])

    def test_direction_probes(self):
        states,mask=bank()
        self.assertEqual(states.shape,(2,5028,2))
        self.assertEqual(int(mask.sum()),2077)
        out=scores(np.array([[0,0,2,1],[2,0,0,2]]))
        self.assertEqual((out["switch"],out["both_along"],out["same_left"]),(75,25,25))


class PairTests(unittest.TestCase):
    def test_no_double_count(self):
        jobs=list(cases())
        self.assertEqual(len({paths(arm,s)[2] for _,arm,s in jobs}),45)
        tr=[replay.track_path(k,a,s,b) for k in study.PARTS for a,s in replay.conditions(k)
            for b in replay.marks(k,a,s)]
        self.assertEqual((len(tr),len(set(tr))),(956,911))
        self.assertEqual(len(replay.marks("keep","R",42069)),6)
        self.assertEqual(len(replay.marks("reset","R",42069)),10)
        self.assertEqual(replay.track_path("keep","RBC",42069,0),
                         replay.track_path("reset","RBC",42069,0))

    def test_first_hit_is_distinct(self):
        y=[-200]*5+[-140]*5+[-200]*260
        self.assertEqual((measure(y)["first"],measure(y)["rolling170"]),(6,10))
        self.assertIsNone(measure([-200]*270)["rolling170"])

    def test_paired_effect(self):
        x=m.paired_summary([3,-2,1,0])
        self.assertEqual((x["avg"],x["median"],x["positive"],x["tie"],x["negative"]),(.5,.5,2,1,1))
        self.assertAlmostEqual(x["loo_min"],-1/3)
        self.assertAlmostEqual(x["loo_max"],4/3)

    def test_original_prefix_is_never_scored(self):
        old,folder=study.old_curve("keep","RBC",42069)
        current=validate("RBC",42069,deep=True)
        self.assertEqual((len(old),len(current)),(270,270))
        self.assertEqual((sum(old),sum(current)),(-38027,-39096))
        self.assertEqual(old[0],current[0])
        self.assertAlmostEqual((sum(current[:50])-sum(old[:50]))/50,.86)

    def test_summary_units(self):
        t=m.summarize_trials(m.observations(sample(10)))
        g=m.group_trials([t,t])
        self.assertEqual(g["n_trials"],128)
        self.assertEqual(g["n_seeds"],2)
        self.assertEqual(g["success"],96)
        self.assertEqual(g["success_pct"],75.)
        self.assertAlmostEqual(g["gain"],t["gain"])

    def test_table_deterministic_and_verified(self):
        with tempfile.TemporaryDirectory(dir=study.ROOT/'.runs/improvements') as d:
            p=Path(d)/"test.csv.gz"
            data=[dict(seed=42069,above_floor=None,reward=-200)]
            a=study.table(p,data,False)
            b=study.table(p,data,True)
            self.assertEqual(a,b)
            with gzip.open(p,"rt",encoding="utf-8-sig",newline="") as f:
                self.assertEqual(list(csv.DictReader(f))[0]["above_floor"],"")
            p.write_bytes(b"x")
            with self.assertRaises(RuntimeError):
                study.table(p,data,True)


if __name__=="__main__":
    unittest.main()
