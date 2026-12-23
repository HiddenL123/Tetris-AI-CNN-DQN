"""V2.1 regression checks; native tests require the existing ABI 9 build."""
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from curriculum.acquisition.run_az_curriculum import public_bag,family_weights,tetris_root,rollout
from curriculum.distillation.run_dynamic_policy import engine
from evaluation.calibrate_az_value import fit_affine,metrics
from rl.pbt.run_az_ranked_pbt import sample_battle,distinct_archive
from tetris_ai.az_population import choose_donors,replay_mix,offense_groups,match
from tetris_ai.az_replay import write_policy,read_policy
from tetris_ai.az_value import potential,shaped_target,base_values
from tetris_ai.learning import recoverability_potential
from tetris_ai.dynamic_policy import pack_batch,encode_board
from tetris_ai import native_search as native

class PopulationTests(unittest.TestCase):
    def test_donor_and_mix(self):
        self.assertEqual(choose_donors([3,0,2,1,4,5]),{5:3,4:0})
        self.assertEqual(replay_mix(32,.25,.25),(16,8,8))
        self.assertEqual(replay_mix(1,.25,.25),(1,0,0))
        with self.assertRaises(ValueError):replay_mix(32,.75,.25)

    def test_archive_preserves_distinct_ranked_sources(self):
        a=dict(entry={'sha256':'a'},score=[1,0,.2],tactical_success=.2)
        b=dict(entry={'sha256':'b'},score=[0,0,.3],tactical_success=.9)
        self.assertEqual(distinct_archive([b,a,a]),[a,b])
        self.assertEqual(distinct_archive([a,b],tactical=True),[b,a])

    def test_offense_windows_preserve_returns(self):
        rows=[dict(return_value=i,generated=0,attack_event=False) for i in range(10)]
        rows[6].update(generated=4,attack_event=True)
        groups=offense_groups(rows,window=3)
        self.assertEqual([r['return_value'] for r in groups['offense']],[4,5,6])
        self.assertEqual(len(groups['normal']),7)
        self.assertEqual(offense_groups(rows,recovery=True),{'recovery':rows})
        mixed,fallback=sample_battle(random.Random(1),{'normal':rows,'offense':[],'recovery':[]},10,.2,.2)
        self.assertEqual(len(mixed),10);self.assertEqual(fallback,4)

    def test_public_bag_and_family_weights(self):
        t=public_bag(0,[1,2,3,4,5],random.Random(1),phase_hint=0)
        self.assertEqual(t.remaining,{6})
        t.advance([2,3,4,5,6],1)
        self.assertEqual(t.remaining,set())
        with self.assertRaises(ValueError):public_bag(0,[0]*5,random.Random(1))
        weights=family_weights([dict(family='a',eligible=True,success=False),
            dict(family='b',eligible=True,success=True),dict(family='a',eligible=False)])
        self.assertEqual(weights,{'a':1.25,'b':.25})

    def test_policy_replay_roundtrip_and_hash(self):
        enc=(np.zeros((22,10),np.float32),np.zeros(52,np.float32),np.zeros(50,np.float32),
             np.zeros((2,17),np.float32),np.zeros((2,4),np.int64))
        p=np.array([.2,.8],np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'policy.pt'
            item=write_policy(path,[(enc,p)])
            result=read_policy(item)
            np.testing.assert_array_equal(result[0][1],p)
            with self.assertRaises(ValueError):read_policy(item|{'sha256':'changed'})
            with self.assertRaises(ValueError):write_policy(Path(folder)/'bad.pt',[(enc,p*2)])

    def test_exact_dqn_potential_conversion(self):
        boards=np.random.default_rng(17).integers(0,2,size=(5,22,10))
        expected=[.7*recoverability_potential(b[2:]) for b in boards]
        np.testing.assert_allclose(potential(boards,.7),expected)
        base=np.arange(5,dtype=float)
        shaped=[shaped_target(z,b,.7,'dqn-shaped') for z,b in zip(base,boards)]
        np.testing.assert_allclose(base_values(shaped,boards,.7,'dqn-shaped'),base,atol=1e-10)

    def test_calibration_fit_and_negative_slope(self):
        x=np.arange(10,dtype=float);y=2*x+3
        result=fit_affine(x,y)
        self.assertAlmostEqual(result['scale'],2)
        self.assertAlmostEqual(result['bias'],3)
        self.assertLess(metrics(result['scale']*x+result['bias'],y)['mae'],1e-10)
        self.assertIsNone(fit_affine(x,-y))
        self.assertIsNone(fit_affine(np.ones(10),y))

class TinyPolicy(torch.nn.Module):
    observation_version=4
    recovery_weight=1.
    canonicalize=False
    def __init__(self):
        super().__init__();self.w=torch.nn.Parameter(torch.tensor(.1))
    def forward(self,b,s,e,a,c,owner):
        return self.w*(a[:,1]+.2*a[:,0]),self.w+s[:,9]*0
    @torch.inference_mode()
    def evaluate(self,b,t,moves):
        inputs,_=pack_batch([encode_board(b,t,moves,self.canonicalize)],'cpu')
        l,v=self(*inputs);return l.softmax(0).numpy(),float(v[0])

class NativePopulationTests(unittest.TestCase):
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
        try:engine()
        except RuntimeError as e:self.skipTest(str(e))
        self.a=SimpleNamespace(cap=3,depth=2,simulations=4,batch_leaves=2,cpuct=4.,
            widen_k=6.,widen_alpha=.5,noise=.05,noise_alpha=.15,temperature=1.,
            explore_pieces=10,value_mode='network',value_scale=1.,value_bias=0.,
            tactical_depth=4,tactical_slack=2,app_tolerance=.05,blind_cnn=False)
        self.model=TinyPolicy().eval()

    def test_both_mixed_seats_and_actual_returns(self):
        for seat in (0,1):
            policies=(self.model,'balanced') if seat==0 else ('balanced',self.model)
            rows,details=match(self.a,*policies,71,'balanced',search_seats=(seat,),record_seats=(seat,))
            self.assertEqual(details[seat]['outcome'],'capped')
            self.assertEqual(len(rows),3)
            self.assertTrue(all(r['seat']==seat and r['visits'].sum()==4 for r in rows))
            z=0.
            for r in reversed(rows):
                z=r['reward']+.99*z;self.assertAlmostEqual(r['return'],z)
            for g in details:self.assertEqual(g['generated'],g['sent']+g['cancelled'])

    def test_leaf_modes_and_true_selfplay(self):
        for mode in ('heuristic','zero'):
            self.a.value_mode=mode
            rows,details=match(self.a,self.model,self.model,72,'balanced',search_seats=(0,1),record_seats=(0,1))
            self.assertEqual(len(rows),6)
            self.assertTrue(all(r['visits'].sum()==4 for r in rows))
            self.assertEqual({r['seat'] for r in rows},{0,1})

    def test_tetris_reference_on_public_bag(self):
        root=tetris_root(self.model,73,1)
        self.assertIsNotNone(root)
        _,result=rollout(self.a,self.model,root,73,search=False)
        self.assertTrue(result['eligible'])
        self.assertGreater(result['expected'],0)
        self.assertEqual(result['target_app'],result['expected'])

if __name__=='__main__':unittest.main()
