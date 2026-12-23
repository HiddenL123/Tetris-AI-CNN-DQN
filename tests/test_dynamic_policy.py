"""V2 geometry, dynamic policy, and transfer regressions."""
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.dynamic_policy import (DynamicPolicyValue, MIRROR, mirror_pose,
    mirror_position, canonical_position, encode_position, encode_board,
    pack_batch, legal_moves, save_model, load_model)
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.pruned_combined import PrunedCombinedCNN
from tetris_ai.rules import Rules
from tetris_ai.tetris import TETROMINOS
from curriculum.distillation.run_dynamic_policy import targets


def fixture():
    board=np.zeros((22,10),np.uint8);board[21,9]=1
    state=dict(current=0,hold=2,queue=[1,3,4,5,6],bag_remaining=[],
        pose=[3,0],rotation=0,last_move=None,hold_used=False,combo=-1,b2b=0,
        pending=[[2,2.]],clock=0.,rate=1.,rules=asdict(Rules()),garbage_queue=[],
        last_lines=0,last_spin='No',last_attack=0,recovery_weight=1.,observation_version=4)
    actions=[((-2,18),90,False,'other'),((0,20),0,False,''),((6,20),0,True,'rotate')]
    return board,state,actions


def small_source(attention=False):
    return PrunedCombinedCNN(
        width=8, compression=2, encoding='onehot',
        cross_attention=attention, self_attention=attention,
        base_projection=16, base_value_hidden=8, base_action_hidden=8,
        delta_hidden=8, row_channels=2, column_channels=2,
    )


class GeometryTests(unittest.TestCase):
    def test_all_mirror_shapes(self):
        for p in range(7):
            for r in (0,90,180,270):
                for pos in ((-3,-2),(0,0),(3,7),(9,21)):
                    q,rr=mirror_pose(p,pos,r)
                    cells={(9-pos[0]-dx,pos[1]+dy) for dx,dy in TETROMINOS[p][r]}
                    self.assertEqual(cells,{(q[0]+dx,q[1]+dy) for dx,dy in TETROMINOS[MIRROR[p]][rr]})
                    self.assertEqual(mirror_pose(MIRROR[p],q,rr),(pos,r))

    def test_reflected_encoding_matches(self):
        b,s,a=fixture()
        mb,ms,ma=mirror_position(b,s,a)
        bb,ss,aa=mirror_position(mb,ms,ma)
        np.testing.assert_array_equal(bb,b);self.assertEqual(ss,s);self.assertEqual(aa,a)
        for x,y in zip(encode_position(b,s,a),encode_position(mb,ms,ma)):
            np.testing.assert_array_equal(x,y)
        x=encode_position(b,s,a,False)
        self.assertEqual(x[3].shape,(3,17))
        self.assertEqual(x[4][0].tolist(),[180,190,200,210])
        self.assertEqual(len(set(map(tuple,x[3]))),3)

    def test_partial_teacher_policy(self):
        row=dict(q=np.array([1.,2.,3.]),roots=np.array([0,1]),scores=np.array([4.,1.]))
        p,v=targets(row,1.,1.,1.)
        q=np.exp(row['q']-3);q/=q.sum()
        self.assertAlmostEqual(float(p.sum()),1.,places=6)
        self.assertAlmostEqual(float(p[2]),q[2],places=6)
        self.assertGreater(p[0],p[1]);self.assertEqual(v,4.)


class ModelTests(unittest.TestCase):
    def test_shared_piece_context_and_board_heights(self):
        from tetris_ai.residual_policy import ResidualPolicyValue

        torch.set_num_threads(1)
        source = small_source(attention=True)
        inputs, _ = pack_batch([encode_position(*fixture())], 'cpu')
        inputs[1][0, :7] = torch.tensor([0, -1, 1, 2, -1, 4, 5])
        for cls, height in ((DynamicPolicyValue, 20), (ResidualPolicyValue, 22)):
            with self.subTest(model=cls.__name__):
                model = cls(source).eval()
                tokens, heights = [], []
                model.delta.piece_project.register_forward_pre_hook(
                    lambda _, args: tokens.append(args[0].argmax(-1).tolist()))
                model.delta.stem.register_forward_pre_hook(
                    lambda _, args: heights.append(args[0].shape[2]))
                model(*inputs)
                self.assertEqual(tokens, [[[0, 7, 1, 2, 8, 4, 5, 8]]])
                self.assertEqual(heights, [height])
                self.assertFalse(hasattr(model.delta, 'q'))
                self.assertTrue(hasattr(source.delta, 'q'))


    def test_ragged_forward_gradient_and_roundtrip(self):
        torch.set_num_threads(1)
        source = small_source()
        model=DynamicPolicyValue(source).eval()
        self.assertTrue(torch.equal(model.base.conv1.weight,source.base.conv1.weight))
        self.assertTrue(torch.equal(model.delta.blocks[0].c1.weight,source.delta.blocks[0].c1.weight))
        b,s,a=fixture()
        first=encode_position(b,s,a);second=encode_position(b,s,a[:1])
        inputs,lengths=pack_batch([first,second],'cpu')
        logits,v=model(*inputs)
        self.assertEqual(lengths,[3,1]);self.assertEqual(tuple(logits.shape),(4,))
        self.assertEqual(tuple(v.shape),(2,));self.assertTrue(torch.isfinite(logits).all())
        single,_=pack_batch([first],'cpu')
        expected,_=model(*single)
        torch.testing.assert_close(logits[:3],expected,rtol=1e-4,atol=1e-5)
        rev,_=pack_batch([encode_position(b,s,list(reversed(a)))],'cpu')
        reversed_logits,_=model(*rev)
        torch.testing.assert_close(reversed_logits,expected.flip(0))
        (logits.square().mean()+v.square().mean()).backward()
        self.assertIsNotNone(model.policy[0].weight.grad)
        self.assertIsNotNone(model.base.conv1.weight.grad)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pth';save_model(path,model,{'test':True})
            copy=load_model(path)
            with torch.no_grad():
                l2,v2=copy(*inputs)
            torch.testing.assert_close(l2,logits.detach())
            torch.testing.assert_close(v2,v.detach())


class ResidualModelTests(unittest.TestCase):
    def test_residual_transfer_ragged_and_roundtrip(self):
        from tetris_ai.residual_policy import ResidualPolicyValue, RESIDUAL_ARCH
        torch.set_num_threads(1)
        source = small_source()
        model=ResidualPolicyValue(source).eval()
        self.assertFalse(hasattr(model,'base'))
        self.assertEqual(len(model.delta.blocks)+len(model.extension),5)
        self.assertTrue(torch.equal(model.delta.stem.weight,source.delta.stem.weight))
        self.assertTrue(torch.equal(model.delta.blocks[2].c2.weight,source.delta.blocks[2].c2.weight))
        self.assertTrue(torch.count_nonzero(model.extension[0].c2.weight)==0)
        self.assertTrue(torch.count_nonzero(model.preview_attention.out_proj.weight)==0)
        b,s,a=fixture()
        first=encode_position(b,s,a)
        second=encode_position(b,s,a[:1])
        packed,lengths=pack_batch([first,second],'cpu')
        logits,values=model(*packed)
        self.assertEqual(lengths,[3,1])
        self.assertEqual(tuple(logits.shape),(4,))
        self.assertEqual(tuple(values.shape),(2,))
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(values).all())
        single,_=pack_batch([first],'cpu')
        expected,sv=model(*single)
        torch.testing.assert_close(logits[:3],expected,rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(values[:1],sv,rtol=1e-4,atol=1e-5)
        reverse,_=pack_batch([encode_position(b,s,list(reversed(a)))],'cpu')
        rl,rv=model(*reverse)
        torch.testing.assert_close(rl,expected.flip(0))
        torch.testing.assert_close(rv,sv)
        # An empty action list can still be evaluated for the state value.
        empty,_=pack_batch([encode_position(b,s,[])],'cpu')
        el,ev=model(*empty)
        self.assertEqual(el.numel(),0);torch.testing.assert_close(ev,sv)
        loss=logits.square().mean()+values.square().mean()
        loss.backward()
        self.assertIsNotNone(model.delta.stem.weight.grad)
        self.assertIsNotNone(model.policy[0].weight.grad)
        self.assertIsNotNone(model.shape_encoder[0].weight.grad)
        self.assertIsNotNone(model.preview_attention.out_proj.weight.grad)
        self.assertIsNotNone(model.extension[0].c2.weight.grad)
        inherited={id(p) for p in model.backbone_parameters()}
        self.assertIn(id(model.delta.stem.weight),inherited)
        self.assertNotIn(id(model.shape_encoder[0].weight),inherited)
        self.assertNotIn(id(model.extension[0].c2.weight),inherited)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pth'
            save_model(p,model,{'test':True})
            loaded=load_model(p)
            self.assertEqual(loaded.architecture,RESIDUAL_ARCH)
            with torch.no_grad():l2,v2=loaded(*packed)
            torch.testing.assert_close(l2,logits.detach())
            torch.testing.assert_close(v2,values.detach())

    def test_geometry_features_exact_line_count(self):
        from tetris_ai.residual_policy import ResidualPolicyValue
        # Horizontal I completes row 21 with four missing cells.
        board=torch.zeros(2,1,22,10)
        board[0,0,21,4:]=1
        board[1,0,18:22,1:]=1
        cells=torch.tensor([[210,211,212,213],[180,190,200,210]])
        owner=torch.tensor([0,1])
        feat=ResidualPolicyValue.geometry_features(board,cells,owner)
        torch.testing.assert_close(feat[:,0],torch.tensor([.25,1.]))
        torch.testing.assert_close(feat[:,1],torch.ones(2))
        torch.testing.assert_close(feat[:,2],torch.tensor([1.,.25]))
        self.assertTrue(torch.isfinite(feat).all())


class NativeCoverageTests(unittest.TestCase):
    def test_legal_sets_and_executable_paths(self):
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.configure_full,native._full_mode=='1')
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast');native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES);native.configure_full(True)
        for seed in (57201,57202,57203):
            env=BattleMatch('balanced','balanced',seed=seed,max_pieces=12,observation_version=4)
            b=env.player;tracker=PublicBagTracker(b.current_piece,b.queue)
            while not env.outcome:
                entries=env.get_next_states();moves=dict(legal_moves(b))
                self.assertEqual(set(moves),set(entries))
                encoded=encode_board(b,tracker,list(moves.items()))
                self.assertEqual(len(encoded[3]),len(entries))
                for a in list(moves)[::max(1,len(moves)//4)]:
                    first=b.clone_for_search();second=b.clone_for_search()
                    first.play_moves(a,move_seq=entries[a][1],mode='realistic')
                    second.play_moves(a,move_seq=moves[a],mode='realistic')
                    np.testing.assert_array_equal(first.board,second.board)
                    self.assertEqual((first.current_piece,first.held_piece,first.queue,first.last_attack,first.last_spin),
                                     (second.current_piece,second.held_piece,second.queue,second.last_attack,second.last_spin))
                a=max(entries,key=lambda k:float(entries[k][0][1][7]-.7*entries[k][0][1][9]))
                draws=1+int(a[2] and b.held_piece==-1)
                _,done=env.step(a,entries[a][1],mode='realistic')
                if not done:tracker.advance(b.queue,draws)


if __name__=='__main__':unittest.main()
