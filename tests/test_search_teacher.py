import copy
import random
import unittest
import numpy as np
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.search_teacher import choose,public_board


class BoardScorer:
    def batch_predict(self, states, device):
        return [float(s[1][7]-.1*s[1][9]-.01*s[1][11]) for s in states]


class SearchTeacherTests(unittest.TestCase):
    def test_private_rng_bag_hidden_cells_do_not_affect_labels(self):
        env=BattleMatch('balanced','balanced',42,100,recovery_weight=1.)
        entries=list(env.get_next_states().items())
        original=copy.deepcopy(env.player)
        altered=copy.deepcopy(original)
        altered.bag=list(reversed(altered.bag))
        altered.piece_rng.seed(999)
        altered.board[0]=[1]*10
        rng=random.getstate()
        a=choose(original,entries,BoardScorer(),'cpu',depth=3,width=1,scenarios=1)
        b=choose(altered,entries,BoardScorer(),'cpu',depth=3,width=1,scenarios=1)
        self.assertEqual(a,b)
        self.assertEqual(random.getstate(),rng)
        self.assertEqual(original.board,env.player.board)
        self.assertEqual(original.queue,env.player.queue)
        self.assertEqual(original.piece_rng.getstate(),env.player.piece_rng.getstate())

    def test_public_clone_and_legal_hold_playback(self):
        env=BattleMatch('combo','balanced',43,100,recovery_weight=1.)
        entries=list(env.get_next_states().items())
        index,_=choose(env.player,entries,BoardScorer(),'cpu',depth=2,width=1,scenarios=1)
        fast,real=copy.deepcopy(env),copy.deepcopy(env)
        action,(_,sequence)=entries[index]
        a=fast.step(action,sequence,mode='fast')
        b=real.step(action,sequence,mode='realistic')
        self.assertEqual(a,b)
        self.assertEqual(fast.player.board,real.player.board)
        clone=public_board(env.player)
        self.assertEqual(clone.queue,env.player.queue)
        self.assertTrue(all(i==-1 for i in clone.bag))


if __name__=='__main__':unittest.main()
