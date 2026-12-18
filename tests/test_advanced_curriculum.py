import copy
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from curriculum.external.advanced import certify, engine, transform, triple


class AdvancedTests(unittest.TestCase):
    def test_elevated_triple_and_hold(self):
        teacher = SimpleNamespace(observation_version=4,recovery_weight=1.)
        for seed in (0,1):
            env,path,stream = triple(teacher,random.Random(seed),seed)
            old = copy.deepcopy(env.player.board)
            root,keys,known = transform(env,path,stream,4,2,bool(seed),seed)
            self.assertEqual(env.player.board,old)
            self.assertEqual(root.player.board[:-4],old[4:])
            self.assertEqual(len(known),len(path)+seed)
            self.assertFalse(root.player.pending)
            end = copy.deepcopy(root)
            for key in keys:
                engine.advance(end,(key,end.get_next_states()[key]))
            self.assertTrue(engine.hit(end,3))
            self.assertFalse(engine.hit(end))
            with patch.object(engine,'greedy',return_value=(False,end,[])):
                row = certify(root,keys,3,teacher,'cpu')
                self.assertEqual(row['goal_lines'],3)
                self.assertEqual(len(row['nodes']),len(path))
                self.assertIsNone(certify(root,keys,2,teacher,'cpu'))
            with patch.object(engine,'greedy',return_value=(True,end,[])):
                self.assertIsNone(certify(root,keys,3,teacher,'cpu'))

    def test_hidden_rows_rejected(self):
        teacher = SimpleNamespace(observation_version=4,recovery_weight=1.)
        env,path,stream = triple(teacher,random.Random(0),0)
        self.assertIsNone(transform(env,path,stream,17,1,False,0))
