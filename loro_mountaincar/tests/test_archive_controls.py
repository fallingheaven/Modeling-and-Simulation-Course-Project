"""Checks for the equal-budget archive, paired starts and non-overlapping runs."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_step6_cache import load_corpus
from dataset_utils import build_transition_dataset, transition_corpus_sha256
from evaluate_archive32 import query
from improvement_data import SEEDS
from status_improvements import cases, MAIN, SUPP, CONFIRM, ARCHIVE
from summarize_improvements import all_cases, paths
from train_archive32 import (ARMS, CHECK, SMALL, HEADS, SHIFT, MATCH, OBJECTIVE,
                             seeds, train_set, reused, height, folder, run_path)
from train_followups import MORE


class ArchiveControls(unittest.TestCase):
    def test_registry(self):
        existing = list(cases())
        self.assertEqual(set(ARMS), set(ARCHIVE))
        main = set((a, s) for phase, a, s, *_ in existing if phase != 'archive32')
        self.assertEqual(main, set(all_cases()))
        self.assertEqual(len(set((a, s) for _, a, s, *_ in existing)), len(existing))
        self.assertEqual(len(set(p for _, _, _, _, p, _, _ in existing)), len(existing))
        self.assertEqual(len(set(t for _, _, _, _, _, t, _ in existing)), len(existing))
        mandatory = [x for x in existing if x[1] in MAIN + SUPP + CONFIRM + ARCHIVE]
        self.assertEqual(len(mandatory), 235)
        self.assertEqual(Counter(x[0] for x in mandatory),
                         dict(main=65, supplement=65, confirm=25, archive32=80))
        self.assertEqual(sum(x[-1] for x in mandatory), 17)
        for phase, a, s, n, p, t, old in existing:
            if phase == 'archive32':
                self.assertEqual((p, t, n, old), (run_path(a, s), folder(a, s)/'tests', height(a), reused(a, s)))
                self.assertIn(s, MORE if a in CHECK else SEEDS)
                self.assertIn(s, seeds(a))
            else:
                self.assertEqual((p, t, n), paths(a, s)[:3])

    def test_matched_budget(self):
        seven = load_corpus('7b', 30)
        matched, original = train_set('M7'), train_set('R')
        self.assertEqual(matched.episode_lengths, [100]*30)
        self.assertEqual(matched.episode_lengths, original.episode_lengths)
        for field in ('actions', 'observations', 'next_observations', 'rewards'):
            x = getattr(seven, field)
            reference = np.concatenate([x[j:j+100] for j in range(0, 6000, 200)])
            np.testing.assert_array_equal(getattr(matched, field), reference)
        np.testing.assert_array_equal(matched.observations[::100], original.observations[::100])
        np.testing.assert_array_equal(matched.terminals, original.terminals)
        self.assertNotEqual(transition_corpus_sha256(matched), transition_corpus_sha256(original))
        self.assertEqual(int(sum(seven.terminals)), 30)

    def test_zero_holdout_leakage(self):
        small, original = train_set('R10'), train_set('R')
        test_x, test_y = query('held_out')
        self.assertEqual(len(test_x), 2000)
        self.assertEqual(small.episode_lengths, [100]*10)
        np.testing.assert_array_equal(np.vstack((small.observations, test_x)), original.observations)
        np.testing.assert_array_equal(np.concatenate((small.actions, test_y)), original.actions)
        np.testing.assert_array_equal(query('32b')[0], original.observations)
        np.testing.assert_array_equal(query('7b')[1], train_set('M7').actions)
        self.assertEqual([int((test_y == k).sum()) for k in range(3)], [969, 23, 1008])

    def test_equal_inputs_by_objective(self):
        for group in (CHECK, MATCH, SMALL, SHIFT, HEADS):
            inputs = {transition_corpus_sha256(train_set(a)) for a in group}
            self.assertEqual(len(inputs), 1)
            if group != HEADS:
                self.assertEqual([OBJECTIVE.get(a, 'td') for a in group], ['td', 'margin', 'bc'])
        repeated = {transition_corpus_sha256(train_set(a)) for a in (*CHECK, *HEADS, *SHIFT, 'RBCperm')}
        self.assertEqual(len(repeated), 1)
        self.assertEqual(OBJECTIVE['RBCperm'], 'perm_bc')

    def test_action_alignment(self):
        data = train_set('R')
        for kind, x in [('standard', data.observations), ('author_shift', data.next_observations)]:
            ds = build_transition_dataset(data, kind)
            self.assertEqual(ds.transition_count, 3000)
            self.assertEqual(ds.dataset_info.action_size, 3)
            np.testing.assert_array_equal(np.concatenate([e.observations for e in ds.episodes]), x)
            np.testing.assert_array_equal(np.concatenate([e.actions.ravel() for e in ds.episodes]), data.actions)


if __name__ == '__main__':
    unittest.main()
