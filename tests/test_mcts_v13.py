"""V1.3 exact keys, candidate-level caching and graph/session invariants."""
import copy
import pickle
import random
import unittest

import numpy as np
import torch
from torch import nn

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, sampled_board
from tetris_ai.mcts_search import EvaluationCache, Search, Node, choose
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.search_cache import BoundedCache, candidate_key, expansion_key, graph_key


class Evaluator(nn.Module):
    observation_version=4
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.tensor(1.))
        self.calls=0
        self.samples=0
        self.eval()
    def batch_predict(self,states,device):
        self.calls+=1
        self.samples+=len(states)
        scale=float(self.weight.detach())
        return [scale*float(s[1][7]*.2-s[1][9]*.3-s[1][11]*.01) for s in states]


class V13Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(native.configure_full,native._full_mode=='1')
        native.configure_full(False)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        native.configure_packed(False);native.configure_arena(False)
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.clear_geometry_cache)
        self.addCleanup(native.clear_move_cache)
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.clear_geometry_cache();native.clear_move_cache()
        self.model=Evaluator()
        self.cache=EvaluationCache(128)
        self.cache.bind(self.model,'cpu')

    def search(self):
        return Search(self.model,'cpu',.15,.8,2.,.5,None,256,self.cache)

    def test_individual_q_cache_and_frontier_duplicates(self):
        b=VersusBoard(seed=43)
        entries=list(b.get_next_states().items())
        a,c=entries[0],entries[-1]
        # A different observation of opponent summaries is masked to the same
        # neural input. Hold/queue/rules/action data are not masked.
        action,(obs,seq)=a
        altered=(obs[0],obs[1].copy(),obs[2])
        altered[1][20:23]=[.7,.8,.9]
        d=(action,(altered,seq))
        engine=self.search()
        q=engine.predict([a,c,a,d,c],limit=1)
        self.assertEqual(self.model.samples,2)
        self.assertEqual(engine.timings['frontier_duplicates'],3)
        np.testing.assert_array_equal(q,[q[0],q[1],q[0],q[0],q[1]])
        np.testing.assert_array_equal(engine.predict([c,a]),[q[1],q[0]])
        self.assertEqual(self.model.samples,2)
        self.assertEqual(engine.timings['sample_hits'],2)
        changed=(obs[0],obs[1].copy(),obs[2].copy())
        changed[2][0]+=1
        self.assertNotEqual(candidate_key(obs),candidate_key(changed))

    def test_cache_bounds_and_weight_invalidation(self):
        small=BoundedCache(2)
        small.put('a',0.);small.put('b',1.)
        self.assertEqual(small.get('a'),0.)
        small.put('c',2.)
        self.assertIsNone(small.get('b'))
        entries=list(VersusBoard(seed=43).get_next_states().items())
        self.search().predict(entries)
        self.assertGreater(len(self.cache.samples.data),0)
        self.cache.expansions.put('fixture',([],None))
        self.cache.bind(self.model,'cpu')
        self.assertGreater(len(self.cache.samples.data),0)
        with torch.no_grad():self.model.weight.add_(1.)
        self.cache.bind(self.model,'cpu')
        self.assertFalse(self.cache.samples.data)
        self.assertFalse(self.cache.expansions.data)

    def test_graph_key_and_shared_node_are_conservative(self):
        b=VersusBoard(seed=43)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        a=sampled_board(b,tracker,25,77)
        engine=self.search()
        n=engine.intern(a,100,5)
        self.assertIs(engine.intern(copy.deepcopy(a),100,5),n)
        self.assertEqual(engine.timings['graph_hits'],1)
        self.assertIsNot(engine.intern(copy.deepcopy(a),101,5),n)
        self.assertIsNot(engine.intern(copy.deepcopy(a),100,4),n)
        for change in (
            lambda b:b.board[0].__setitem__(0,1),
            lambda b:b.queue.reverse(),
            lambda b:b.bag.reverse(),
            lambda b:setattr(b,'hold_used',True),
            lambda b:setattr(b,'combo',3),
            lambda b:b.pending.append(Packet(1,b.clock+1)),
            lambda b:setattr(b,'clock',b.clock+1),
        ):
            c=copy.deepcopy(a);change(c)
            self.assertIsNot(engine.intern(c,100,5),n)
        short=copy.deepcopy(a);short.bag=[]
        self.assertIsNone(graph_key(short,100,5,True))
        self.assertIsNot(engine.intern(short,100,5),engine.intern(short,100,5))

    def test_public_expansion_reuse_does_not_reuse_private_future(self):
        b=VersusBoard(seed=43)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        a=sampled_board(b,tracker,25,77)
        c=copy.deepcopy(a);c.bag.reverse();c.piece_rng=random.Random(90)
        self.assertEqual(expansion_key(a,True),expansion_key(c,True))
        self.assertNotEqual(graph_key(a,100,5,True),graph_key(c,100,5,True))
        # Independently build both candidate sets first, including empty hold.
        aa=a.get_next_states(search_only=True);cc=c.get_next_states(search_only=True)
        self.assertEqual(list(aa),list(cc))
        for key in aa:
            for x,y in zip(aa[key][0],cc[key][0]):np.testing.assert_array_equal(x,y)
        engine=self.search()
        n1,n2=Node(a,100,remaining=5),Node(c,100,remaining=5)
        engine.prepare_many([n1,n2])
        self.assertIs(n1.entries,n2.entries)
        np.testing.assert_array_equal(n1.q,n2.q)
        self.assertEqual(engine.timings['expansion_hits'],1)
        previous=self.model.samples
        n3=Node(copy.deepcopy(a),101,remaining=4)
        self.search().prepare(n3)
        self.assertEqual(self.model.samples,previous)
        # Search statistics are not carried in the reusable expansion.
        n1.visits=10
        self.assertEqual(n3.visits,0)
        self.assertFalse(n3.children)

    def test_full_search_budget_and_public_nonmutation(self):
        b=VersusBoard(seed=43)
        b.pending=[Packet(3,2.)]
        tracker=PublicBagTracker(b.current_piece,b.queue)
        entries=list(b.get_next_states().items())
        before=pickle.dumps(b)
        opts=dict(depth=4,root_width=4,scenarios=2,simulations=4,batch_size=256,seed=19)
        i,info=choose(b,entries,self.model,tracker,'cpu',cache=self.cache,**opts)
        self.assertEqual(info['completed_rollouts'],32)
        self.assertTrue(entries[i][1][1])
        self.assertEqual(pickle.dumps(b),before)
        altered=copy.deepcopy(b)
        altered.bag.reverse();altered.piece_rng=random.Random(99)
        j,other=choose(altered,entries,self.model,tracker,'cpu',cache=EvaluationCache(),**opts)
        self.assertEqual(i,j)
        np.testing.assert_allclose(info['scores'],other['scores'])
        # Repeating with the same frozen model reuses cache entries, not old
        # horizon-specific visit counts.
        k,warm=choose(b,entries,self.model,tracker,'cpu',cache=self.cache,**opts)
        self.assertEqual(k,i)
        self.assertEqual(warm['completed_rollouts'],32)
        self.assertLessEqual(warm['evaluated_candidates'],info['evaluated_candidates'])
        np.testing.assert_allclose(warm['scores'],info['scores'])


if __name__=='__main__':unittest.main()
