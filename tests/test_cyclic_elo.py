from collections import Counter
import unittest

from evaluation.cyclic_elo import aggregate, cycles, fit, logit, validate


class CyclicTests(unittest.TestCase):
    def test_three_way_cycle(self):
        ring = [(0,1),(1,2),(2,0)]
        bt,me = fit(3,0,Counter({p:30 for p in ring}))
        for i,j in ring:
            self.assertAlmostEqual(logit(bt,i,j),0.)
            self.assertGreater(logit(me,i,j),0.)
            self.assertAlmostEqual(logit(me,i,j),-logit(me,j,i))

    def test_seed_scoring_excludes_single_seed_and_caps(self):
        games = [(0,1,1,'win'),(0,1,2,'loss'),(0,2,1,'win'),(0,2,2,'capped'),(0,2,3,'draw')]
        self.assertEqual(sum(aggregate(games).values()),3)
        result = validate(3,0,games,2.)
        self.assertEqual(result['games'],2)
        self.assertEqual([r['seed'] for r in result['folds']],[1,2])

    def test_observed_cycles_only(self):
        games = [(i,j,s,r) for s in (1,2) for i,j,r in
                 [(0,1,'loss'),(0,2,'win'),(1,2,'loss')]]
        wins = aggregate(games)
        edges = {(i,j):.6 if wins[i,j] else .4 for i in range(3) for j in range(3) if i!=j}
        triangles,rows = cycles('abcd',wins,edges,games)
        self.assertEqual(triangles,1)
        self.assertEqual(rows[0]['matching_seeds'],2)
        self.assertTrue(rows[0]['fitted_cycle'])
