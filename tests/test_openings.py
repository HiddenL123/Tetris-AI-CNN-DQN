from types import SimpleNamespace
import unittest
import copy

from curriculum.external.advanced import engine, make_root
from curriculum.external.openings import PIECES, mirror, queue_split
from curriculum.guided import pack_demo
from evaluation.diagnostics.triple_shapes import case


class OpeningTests(unittest.TestCase):
    teacher = SimpleNamespace(observation_version=4,recovery_weight=1.)

    def test_separate_first_bag_families(self):
        queues,train,test = queue_split(911717)
        self.assertTrue(all(sorted(q)==sorted(PIECES) for q in queues))
        self.assertEqual(set(train)|set(test),set(queues))
        order = {q.replace('T','') for q in train}
        self.assertTrue(order.isdisjoint(q.replace('T','') for q in test))
        self.assertTrue(order.isdisjoint(mirror(q.replace('T','')) for q in test))

    def test_empty_board_with_hold_and_pivot(self):
        queues,train,_ = queue_split(911717)
        stream = next(q for q in train if q.startswith('T'))
        root = make_root(dict(board=[[0]*10],stream=stream),self.teacher,114)
        self.assertFalse(any(map(any,root.player.board)))
        self.assertEqual([root.player.current_piece]+root.player.queue,
                         [PIECES.index(p) for p in stream[:6]])
        env = copy.deepcopy(root)
        path = []
        for k in queues[stream][0]:
            choices = engine.items(env)
            e = next(e for e in choices if e[0][:3]==k[:3] and (len(path)<5 or e[0]==k))
            path.append(e[0])
            engine.advance(env,e)
        self.assertTrue(engine.hit(env))
        row = dict(env=root,paths=[path],depth=6,nodes=engine.replay_nodes(root,[path]))
        groups = pack_demo(row,spatial=True)
        self.assertEqual(groups['root'][0][2],18*10+path[-1][0][0]+1)
        self.assertEqual(len(groups['intermediate']),4)
        self.assertEqual(len(groups['finish'][0]),2)

    def test_unseen_heights_and_roofs(self):
        for piece in 'LSIT':
            for height in (1,5,11,12):
                self.assertIsNotNone(case(self.teacher,5,piece,height,444))
