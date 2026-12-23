"""ABI 9 V2 stochastic search and replay integration checks."""
import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tetris_ai import native_search as native
from tetris_ai.az_search import Session, choose
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.dynamic_policy import legal_moves, encode_board, pack_batch
from tetris_ai.multiplayer import VersusBoard
from rl.run_az import game, write_game, read_game, objective, stage_schedule, stage_at


class TinyPolicy(torch.nn.Module):
    observation_version=4
    recovery_weight=1.
    canonicalize=False
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.tensor(.1))
        self.seen=[]
    def forward(self,b,s,e,a,c,owner):
        self.seen.extend(zip(s[:,6].detach().cpu().tolist(),e[:,:7].detach().cpu().tolist()))
        return self.w*(a[:,1]+.2*a[:,0]),self.w+s[:,9]*0
    @torch.inference_mode()
    def evaluate(self,b,t,moves):
        inputs,_=pack_batch([encode_board(b,t,moves,self.canonicalize)],'cpu')
        l,v=self(*inputs);return l.softmax(0).numpy(),float(v[0])


class NativeAZTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        self.addCleanup(native.configure_full,native._full_mode=='1')
        self.addCleanup(native.configure_reroot,native._reroot_mode=='1')
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.configure_full(True)
        native.configure_reroot(True)
        self.b=VersusBoard(seed=21,recovery_weight=1.,observation_version=4)
        self.t=PublicBagTracker(self.b.current_piece,self.b.queue)
        self.m=TinyPolicy().eval()

    def test_root_prior_and_private_tail_invariance(self):
        b,t,m=self.b,self.t,self.m
        moves=legal_moves(b)
        expected,_=m.evaluate(b,t,moves)
        with Session() as a,Session() as c:
            i,actual,v,r=choose(b,t,m,a,moves=moves,seed=71,depth=3,simulations=20,batch=4)
            altered=copy.deepcopy(b);altered.bag=[6]*20;altered.piece_rng=random.Random(999)
            j,other,w,s=choose(altered,t,m,c,seed=71,depth=3,simulations=20,batch=4)
        self.assertEqual(actual,other)
        self.assertEqual(i,j)
        np.testing.assert_array_equal(v,w)
        self.assertEqual(int(v.sum()),20)
        self.assertTrue(np.all(v>=0))
        self.assertEqual(r['baseline'],int(expected.argmax()))
        self.assertGreater(r['chance_samples'],0)
        self.assertGreater(r['batches'],0)
        self.assertEqual(r['completed'],20)

    def test_chance_and_matching_reroot(self):
        b,t,m=self.b,self.t,self.m
        # Controlled public remainder; no hidden queue is provided to search.
        t.remaining={1,3,4};b.bag=[1,3,4]
        move=next(x for x in legal_moves(b) if not x[0][2])
        with Session() as session:
            _,_,v,r=choose(b,t,m,session,moves=[move],seed=7,depth=1,simulations=64,batch=8)
            self.assertEqual(int(v[0]),64)
            self.assertEqual(r['chance_outcomes'],3)
            b.play_moves(move[0],move_seq=move[1],mode='realistic')
            b.clock+=1/b.placement_rate;b.resolve_garbage(random.Random(6))
            t.advance(b.queue,1)
            _,_,v,r=choose(b,t,m,session,seed=8,depth=2,simulations=8,batch=2)
            self.assertEqual(r['reroot_match'],1)
            self.assertEqual(int(v.sum()),8)
            # A changed policy must discard all old inference/graph state.
            with torch.no_grad():m.w.add_(.2)
            _,_,v,r=choose(b,t,m,session,seed=8,depth=2,simulations=8,batch=2)
            self.assertEqual(r['reroot_match'],0)

    def test_selfplay_replay_and_backward(self):
        a=SimpleNamespace(cap=3,depth=2,simulations=4,batch_leaves=2,cpuct=4.,
            widen_k=6.,widen_alpha=.5,noise=.25,noise_alpha=.15,temperature=1.,explore_pieces=25)
        rows,g=game(a,self.m,77,'balanced',selfplay=True,explore=True)
        self.assertEqual(g['outcome'],'capped')
        self.assertEqual(len(rows),6)
        self.assertEqual({r['seat'] for r in rows},{0,1})
        self.assertTrue(all(int(r['visits'].sum())==4 for r in rows))
        for seat in (0,1):
            rr=[r for r in rows if r['seat']==seat]
            z=0.
            for r in reversed(rr):
                z=r['reward']+.99*z;self.assertAlmostEqual(r['return'],z)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'game.npz';write_game(p,rows,{'seed':77})
            examples,meta=read_game(p,False,{'seed':77})
            self.assertEqual(len(examples),6)
            self.assertTrue(all(abs(float(x[1].sum())-1)<1e-6 for x in examples))
            self.m.train()
            loss,pol,val=objective(self.m,examples,'cpu',.5)
            self.assertTrue(torch.isfinite(loss))
            loss.backward();self.assertIsNotNone(self.m.w.grad)


class CurriculumTests(unittest.TestCase):
    def test_default_and_stages(self):
        a=SimpleNamespace(recovery_fraction=0.,heuristic_fraction=0.,curriculum=None)
        self.assertEqual(stage_at(stage_schedule(a),3)['recovery_fraction'],0.)
        with tempfile.TemporaryDirectory() as d:
            a.curriculum=Path(d)/'stages.json'
            a.curriculum.write_text('[{"iteration":2,"recovery_fraction":0.3},{"iteration":4,"heuristic_fraction":0.2}]')
            stages=stage_schedule(a)
            self.assertEqual(stage_at(stages,1)['recovery_fraction'],0.)
            self.assertEqual(stage_at(stages,3)['recovery_fraction'],.3)
            self.assertEqual(stage_at(stages,4)['heuristic_fraction'],.2)


if __name__=='__main__':unittest.main()
