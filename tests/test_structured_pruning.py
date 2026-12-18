import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from tetris_ai.model import build_model,load_multiplayer_weights
from tetris_ai.structured_pruning import compact,dimensions,ActivationImportance
from tetris_ai.frozen_opponents import FrozenOpponents
from tetris_ai.dqn_pbt import branch_checkpoint
from rl.run_train import save_weights,train,parser


def inputs(version=4,batch=5):
    from tetris_ai.multiplayer import scalar_features
    board=torch.rand(batch,1,20,10);scalars=torch.zeros(batch,scalar_features(version));action=torch.zeros(batch,5)
    scalars[:,:7]=torch.tensor([1,-1,3,4,5,-1,0]);action[:,3]=6
    return board,scalars,action


class StructuredPruningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def source(self,version=4):
        model=build_model(version,'champion_residual_v2',dict(width=16,compression=4,heads=2,encoding='onehot',cross_attention=False))
        # Test actual nonzero learned corrections, not just the zero-output initialization.
        torch.nn.init.normal_(model.delta.q.weight,std=.02);model.delta.q.bias.data.fill_(.03)
        return model.eval()

    def test_clone_exact_and_recovery_updates_both_branches_without_touching_source(self):
        source=self.source();x=inputs();before={k:v.clone() for k,v in source.state_dict().items()}
        clone,report=compact(source,0)
        torch.testing.assert_close(source(*x),clone(*x),rtol=0,atol=0)
        self.assertEqual(report['source_parameters'],report['parameters'])
        clone.train();clone.optimizer.zero_grad();clone(*x).square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in clone.parameters() if p.grad is not None))
        self.assertGreater(clone.base.fc_conv.weight.grad.abs().sum().item(),0)
        self.assertGreater(clone.delta.q.weight.grad.abs().sum().item(),0)
        clone.optimizer.step()
        for k,v in source.state_dict().items():self.assertTrue(torch.equal(before[k],v))

    def test_compaction_matches_masked_reference_without_changing_normalizers(self):
        for version in (4,5):
            source=self.source(version);x=inputs(version)
            with ActivationImportance(source) as collector:
                with torch.inference_mode():source(*x)
            scores=collector.scores();pruned,report=compact(source,.25,scores)
            self.assertLess(report['parameters'],report['source_parameters'])
            self.assertEqual(source.base.norm3.normalized_shape,pruned.base.norm3.normalized_shape)
            self.assertEqual(source.delta.shared[1].normalized_shape,pruned.delta.shared[1].normalized_shape)
            keep=report['kept_indices'];sizes=dimensions(source);hooks=[]
            def masked(key,start=0):
                def apply(module,args):
                    value=args[0].clone();drop=sorted(set(range(sizes[key]))-set(keep[key]))
                    value[:,[start+i for i in drop]]=0
                    return (value,)
                return apply
            hooks += [source.base.fc_V[0].register_forward_pre_hook(masked('base_projection')),
                source.base.fc_A[0].register_forward_pre_hook(masked('base_projection')),
                source.base.fc_V[2].register_forward_pre_hook(masked('base_value_hidden')),
                source.base.fc_A[2].register_forward_pre_hook(masked('base_action_hidden')),
                source.delta.q.register_forward_pre_hook(masked('delta_hidden'))]
            def spatial(module,args):
                value=args[0].clone();offset=0
                for key,span in [('compression',200),('column_channels',10),('row_channels',20)]:
                    for i in set(range(sizes[key]))-set(keep[key]):value[:,offset+i*span:offset+(i+1)*span]=0
                    offset+=sizes[key]*span
                return (value,)
            hooks.append(source.delta.shared[0].register_forward_pre_hook(spatial))
            try:torch.testing.assert_close(source(*x),pruned(*x),rtol=1e-5,atol=2e-6)
            finally:
                for hook in hooks:hook.remove()
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'pruned.pth';save_weights(path,pruned);loaded=load_multiplayer_weights(path)
                torch.testing.assert_close(pruned(*x),loaded(*x),rtol=0,atol=0)
                pool=FrozenOpponents.from_config(dict(probability=1,models=[str(path)]),'cpu')
                self.assertEqual(pool.models[0].model_config,pruned.model_config)

    def test_training_resume_and_cross_shape_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);model,_=compact(self.source(),.25);weights=root/'model.pth';save_weights(weights,model)
            def run(name,steps,extra):
                args=parser().parse_args(['--output',str(root/name),'--steps',str(steps),'--warmup','2','--memory','16',
                    '--batch-size','2','--train-every','1','--max-pieces','3','--teacher-probability','0',
                    '--self-play-every','0','--self-play-probability','0','--save-every','0','--eval-every','0',
                    '--device','cpu','--threads','1',*extra])
                with contextlib.redirect_stdout(io.StringIO()):train(args)
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
            first=run('first',4,['--init-weights',str(weights),'--init-epsilon','.05','--learning-rate','3e-6'])
            checkpoint=root/'first/checkpoint_latest.pt'
            direct=run('direct',8,['--resume',str(checkpoint)])
            run('split',6,['--resume',str(checkpoint)])
            resumed=run('resumed',8,['--resume',str(root/'split/checkpoint_latest.pt')])
            for key in ('online','target'):
                for k,v in direct[key].items():self.assertTrue(torch.equal(v,resumed[key][k]),k)
            np.testing.assert_array_equal(direct['replay']['priorities'],resumed['replay']['priorities'])
            branch_checkpoint(first,1e-5,seed=123)
            wrong=copy.deepcopy(first);wrong['model_config']['base_projection']-=8
            with self.assertRaises(ValueError):branch_checkpoint(first,1e-5,donor=wrong)
            config=root/'wrong.json';config.write_text(json.dumps(wrong['model_config']))
            with self.assertRaises(ValueError):run('wrong',5,['--resume',str(checkpoint),'--model-config',str(config)])


if __name__=='__main__':unittest.main()
