"""Regression tests for censoring, equal exposure and paired averages."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_improvements import compare, PAIRS, rolling
from status_improvements import cases, SEEDS, EXTRA
from verify_improvements import measure
from write_improvement_tables import MEANING, CONFIRM


class DataTables(unittest.TestCase):
    def test_planned_pairs(self):
        initial = {a for _,a,s,*_ in cases() if s in SEEDS}
        other = {a for _,a,s,*_ in cases() if s in EXTRA}
        self.assertEqual(initial, set(MEANING))
        self.assertEqual(other, set(CONFIRM))
        pairs = [tuple(x.split('-')) for seq in PAIRS.values() for x in seq.split()]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(a != b and a in initial and b in initial for a,b in pairs))
        self.assertEqual(sum(a in other and b in other for a,b in pairs),10)

    def test_earliest_complete_window(self):
        for y, first, when in [([-200.]*270,None,None), ([-170.]*270,1,10),
                               ([-200.]*260+[-170.]*10,261,270)]:
            rec=measure(y)
            self.assertEqual(rec['first'],first)
            self.assertEqual(rec['rolling170'],when)
            self.assertEqual(len(rolling(y)),261)

    def test_common_window_and_loo(self):
        # A 20-block extension with high returns must not inflate this contrast.
        pool={}
        for s in range(5):
            for a in ('R10','R'):
                x=[-160. if a=='R10' and s!=0 else -200.]*270
                if a=='R10':
                    x+=[-100.]*20
                pred={b:dict(fixed=64 if b==290 else 0) for b in (0,10,270,290)}
                pool[a,s]=dict(y=x,anchor=(s,s),snapshots=pred)
        stats,rows=compare('initial','same_horizon','R10','R',range(5),pool)
        self.assertEqual((stats['wins'],stats['ties'],stats['losses']),(4,1,0))
        self.assertEqual((stats['delta'],stats['delta_last50'],stats['delta_fixedend']),(32,32,0))
        self.assertEqual([stats['loo_min'],stats['loo_max']],[30,40])
        self.assertTrue(all(v['blocks']==270 for v in rows))
        with self.assertRaises(ValueError):
            compare('initial','archive','R10','R',range(5),pool)
        pool['R',1]['anchor']=(2,2)
        with self.assertRaises(ValueError):
            compare('initial','same_horizon','R10','R',range(5),pool)


if __name__=='__main__':
    unittest.main()
