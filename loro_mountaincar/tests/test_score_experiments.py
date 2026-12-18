"""Frozen public scoring table, simulated teacher, and experimental controls."""
import sys
from pathlib import Path
import unittest
import gymnasium as gym
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from mountaincar_jev_score import (batch,context,clipped,energy,SCORES,RULE,score_array,
                              ScoreTraining,trajectory)
from prompt_pair import corpus
from train_followups import allowed, data_source, length
from summarize_improvements import all_cases,paths,metrics


class Checks(unittest.TestCase):
    def test_exact_public_rule_coverage(self):
        self.assertEqual(len(SCORES),50)
        for (end,movement,band),v in SCORES.items():
            self.assertEqual(v,1. if end else RULE[movement])
        s=(0.,0.)
        self.assertEqual(context(s,s,False),(False,2,2))
        self.assertEqual(context(s,(0.,.01),False)[1],4)
        self.assertEqual(context((0.,.01),s,False)[1],0)
        self.assertEqual(context(s,(0.,.003),False)[1],3)
        self.assertEqual(context((0.,.003),s,False)[1],1)

    def test_score_view_does_not_shape_native_evaluation(self):
        env=gym.make('MountainCar-v0')
        shadow=gym.make('MountainCar-v0')
        try:
            mod=ScoreTraining(env)
            x=mod.reset(seed=52069)[0]
            shadow.reset(seed=52069)
            for step in range(200):
                a=int(np.sign(x[1]))+1
                b=mod.step(a)
                c=shadow.step(a)
                np.testing.assert_array_equal(b[0],c[0])
                self.assertEqual(c[1],-1.)
                self.assertEqual(b[1],SCORES[context(x,b[0],b[2])])
                self.assertEqual(b[2:4],c[2:4])
                x=b[0]
                if b[2] or b[3]:
                    break
            self.assertEqual(step+1,mod.total)
            np.testing.assert_array_equal(env.reset()[0],shadow.reset()[0])
            self.assertEqual(env.step(2)[1],-1.)
            shadow.step(2)
            np.testing.assert_array_equal(env.unwrapped.state,shadow.unwrapped.state)
        finally:
            env.close()
            shadow.close()

    def test_matched_count_and_truncations(self):
        a,b=clipped(),corpus(batch(0))
        self.assertEqual(a.episode_lengths,b.episode_lengths)
        self.assertEqual(len(a.actions),1372)
        self.assertEqual(sum(int(batch(i)['terminated'].sum()) for i in range(3)),30)
        starts=np.r_[0,np.cumsum(b.episode_lengths)[:-1]]
        np.testing.assert_array_equal(a.observations[starts],b.observations[starts])
        self.assertEqual(len(list(trajectory())),3701)
        self.assertEqual(sum(int(x==1) for x in score_array()),0)
        np.testing.assert_array_equal(data_source('JSoff').actions,data_source('JSon').actions)
        np.testing.assert_array_equal(data_source('JSoff').observations,data_source('JSon').observations)
        self.assertTrue((data_source('JSon').rewards==-1.).all())

    def test_registry_uniqueness(self):
        tasks=list(all_cases())
        self.assertEqual(len(tasks),len(set(tasks)))
        self.assertEqual(len(tasks),len({paths(*o)[0] for o in tasks}))
        self.assertFalse(allowed('A',42069))
        self.assertTrue(allowed('A',42074))
        self.assertEqual(length('Rperm'),270)
        results=metrics([-200.]*2+[-170.]*10+[-200.]*278)
        self.assertEqual(results['first'],3)
        self.assertEqual(results['rolling170'],12)
        self.assertEqual(results['early'],10)


if __name__=='__main__':
    unittest.main()
