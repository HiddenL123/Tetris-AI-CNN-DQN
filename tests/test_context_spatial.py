import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from rl.run_train import parser,train,save_weights,save_checkpoint
from tetris_ai.model import build_model,load_multiplayer_weights
from tetris_ai.context_spatial import ContextSpatialV2,ChampionResidualV2,SpatialAttention,piece_tokens,standard_masks
from tetris_ai.multiplayer import BattleMatch,scalar_features
from tetris_ai.tetris import TETROMINOS
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.dqn_pbt import branch_checkpoint
from tetris_ai.frozen_opponents import FrozenOpponents
from tools.models.migrate_context_spatial import migrate

SMALL=dict(width=16,compression=4,heads=2,encoding='onehot',cross_attention=False)


def inputs(version=4,n=3,device='cpu'):
    b=torch.randint(0,2,(n,1,20,10),device=device).float()
    s=torch.randn(n,scalar_features(version),device=device);a=torch.randn(n,5,device=device)
    s[:,:7]=torch.randint(-1,7,(n,7),device=device).float();a[:,3]=torch.randint(0,7,(n,),device=device).float()
    return b,s,a


class ContextSpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_classic_verification_oracle_and_candidate_packing(self):
        from tools.diagnostics.classic_reference import ClassicOnehot
        from tetris_ai.model import candidate_tensors
        for version in (4, 5):
            model = build_model(version, 'classic_onehot').eval()
            oracle = ClassicOnehot(model.scalar_feature_dim, version).eval()
            oracle.load_state_dict(model.state_dict())
            match = BattleMatch(seed=12, observation_version=version)
            states = [s for s, _ in match.get_next_states().values()][:8]
            batch = candidate_tensors(states, 'cpu')
            self.assertEqual(batch[0].shape, (8, 1, 20, 10))
            with torch.no_grad():
                self.assertTrue(torch.equal(model(*batch), oracle(*batch)))
                self.assertEqual(model.batch_predict(states), oracle(*batch).flatten().tolist())

    def test_engine_geometry_sentinels_and_invalid_ids(self):
        masks=standard_masks()
        for piece,rots in TETROMINOS.items():
            actual={(int(x),int(y)) for y,x in masks[piece].nonzero()}
            self.assertEqual(actual,set(rots[0]))
        self.assertEqual(masks[7:].sum().item(),0)
        b,s,a=inputs();s[:,1]=-1;s[:,2]=-1
        tokens=piece_tokens(s,a);self.assertTrue((tokens[:,1]==7).all());self.assertTrue((tokens[:,2]==8).all())
        for value in (-2,7,.5,float('nan')):
            bad=s.clone();bad[:,0]=value
            with self.assertRaises(ValueError):piece_tokens(bad,a)

    def test_variants_versions_gradients_configs_and_batches(self):
        for version in (4,5):
            for encoding,cross,self_attention in [('onehot',False,False),('flat',False,False),('mask',False,False),
                                                   ('mask',True,False),('mask',True,True),('hybrid',True,False)]:
                cfg=SMALL|dict(encoding=encoding,cross_attention=cross,self_attention=self_attention,auxiliary=True)
                m=build_model(version,'context_spatial_v2',cfg);x=inputs(version)
                y,aux=m.forward_aux(*x);loss=y.square().mean()+aux.square().mean();loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertEqual(y.shape,(3,1));self.assertEqual(aux.shape,(3,6))
                with torch.no_grad():
                    chunk=torch.cat([m(*(z[i:i+1] for z in x)) for i in range(3)])
                torch.testing.assert_close(chunk,y,atol=2e-6,rtol=2e-5)
                with tempfile.TemporaryDirectory() as d:
                    path=Path(d)/'m.pth';save_weights(path,m);n=load_multiplayer_weights(path)
                    self.assertEqual(n.model_config,m.model_config);torch.testing.assert_close(n(*x),m(*x))
        with self.assertRaises(ValueError):build_model(4,'classic_onehot',{'width':64})
        with self.assertRaises(ValueError):build_model(4,'context_spatial_v2',{'unknown':True})

    def test_attention_identity_and_second_update(self):
        for self_attention in (False,True):
            m=SpatialAttention(16,2);x=torch.randn(2,16,20,10);p=None if self_attention else torch.randn(2,8,16)
            opt=torch.optim.Adam(m.parameters(),lr=.001)
            self.assertTrue(torch.equal(m(x,p),x))
            for _ in range(2):
                opt.zero_grad();m(x,p).square().mean().backward();opt.step()
            self.assertGreater(m.attn.in_proj_weight.grad.abs().sum().item(),0)

    def test_geometry_adapter_and_rotation_context(self):
        m=build_model(4,'context_spatial_v2',SMALL|dict(encoding='mask',cross_attention=True))
        x=inputs();b,s,a=x;s[:,1]=-1;s[:,2]=-1
        tokens=piece_tokens(s,a);geometry=m.masks[tokens];flags=torch.nn.functional.one_hot(tokens,9).float()[:,:,7:9]
        self.assertTrue(torch.equal(m(*x),m.forward_geometry(*x,geometry,flags)))
        self.assertTrue((flags[:,1,0]==1).all() and (flags[:,2,1]==1).all())
        custom = geometry.clone()
        custom[:, 0] = 0
        custom[:, 0, 1:4, 2] = 1
        custom[:, 0, 2, 1:4] = 1
        self.assertTrue(torch.isfinite(m.forward_geometry(b,s,a,custom,flags)).all())
        changed=a.clone();changed[:,2]+=90
        self.assertTrue(torch.equal(m.piece_features(s,a),m.piece_features(s,changed)))
        self.assertFalse(torch.equal(m(*x),m(b,s,changed)))
        with self.assertRaises(ValueError):m.forward_geometry(*x,geometry[:,:,:4,:4],flags)

    def test_v5_configured_warm_start_and_frozen_pbt(self):
        from tetris_ai.ranked_pbt import warm_start
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source.pth';save_weights(source,build_model(5,'classic_onehot'))
            migrated=root/'residual.pth';migrate(source,migrated,SMALL|dict(encoding='mask'))
            agent,env,candidates,cfg,opponent,state=warm_start(migrated,
                dict(memory=16,warmup=2,batch_size=2,train_every=1,max_pieces=3),[str(source)],123,3e-6)
            self.assertEqual(agent.model.scalar_feature_dim,64)
            initial=root/'initial.pt';save_checkpoint(initial,agent,env,candidates,cfg,opponent=opponent,training_state=state)
            checkpoint=torch.load(initial,weights_only=False)
            branched=branch_checkpoint(checkpoint,1e-5,seed=456,allow_frozen=True)
            self.assertEqual(branched['model_config']['encoding'],'mask')
            for name,steps,path in [('first',4,initial),('resumed',8,root/'first/checkpoint_latest.pt'),('direct',8,initial)]:
                args=parser().parse_args(['--output',str(root/name),'--resume',str(path),'--steps',str(steps),'--device','cpu','--threads','1'])
                with contextlib.redirect_stdout(io.StringIO()):train(args)
            direct=torch.load(root/'direct/checkpoint_latest.pt',weights_only=False)
            resumed=torch.load(root/'resumed/checkpoint_latest.pt',weights_only=False)
            for k,v in direct['online'].items():self.assertTrue(torch.equal(v,resumed['online'][k]))

    def test_residual_freeze_migration_and_ddqn_shapes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source.pth';dest=root/'migrated.pth'
            original=build_model(4,'classic_onehot');save_weights(source,original)
            migrate(source,dest,SMALL)
            m=load_multiplayer_weights(dest);x=inputs()
            self.assertTrue(torch.equal(original(*x),m(*x)))
            before={k:v.clone() for k,v in m.base.state_dict().items()}
            agent=DDQNAgent(model=m,device='cpu',mem_size=16,replay_start_size=2,candidate_batch_size=2)
            params={id(p) for g in m.optimizer.param_groups for p in g['params']}
            self.assertEqual(params,{id(p) for p in m.parameters() if p.requires_grad})
            env=BattleMatch(seed=12,max_pieces=5);states=[v[0] for v in env.get_next_states().values()][:5]
            batch=[(states[0],states[:3],.1,False,1),(states[1],states[3:],-.2,False,1),(states[2],states,2.,True,1)]
            targets=agent.replay_targets(batch);self.assertEqual(targets.shape,(3,1));self.assertEqual(targets[2].item(),2.)
            for t in batch:agent.memory.add(t)
            _,_,weights=agent.memory.sample(3);self.assertEqual(weights.shape,(3,1))
            for _ in range(3):agent.train(3)
            self.assertFalse(m.base.training)
            self.assertTrue(all(p.grad is None for p in m.base.parameters()))
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.base.state_dict().items()))
            agent.step=999;agent.increment_step()
            self.assertTrue(all(torch.equal(v,agent.target_model.state_dict()[k]) for k,v in m.state_dict().items()))
            self.assertFalse(hasattr(agent.target_model,'optimizer'))
            with self.assertRaises(FileExistsError):migrate(source,dest,SMALL)
            pool=FrozenOpponents.from_config(dict(probability=1,models=[str(dest)]),'cpu')
            self.assertEqual(pool.models[0].model_config,m.model_config)

    def test_fresh_and_full_resume_config_and_pbt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source.pth';save_weights(source,build_model(4,'classic_onehot'))
            migrated=root/'migrated.pth';migrate(source,migrated,SMALL)
            def run(name,steps,extra):
                args=parser().parse_args(['--output',str(root/name),'--steps',str(steps),'--warmup','2','--memory','16',
                    '--batch-size','2','--train-every','1','--self-play-every','2','--self-play-probability','1',
                    '--device','cpu','--threads','1','--max-pieces','3','--eval-every','0','--save-every','0',*extra])
                with contextlib.redirect_stdout(io.StringIO()):train(args)
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
            fresh=run('start',4,['--init-weights',str(migrated)])
            self.assertEqual(fresh['step'],4);self.assertEqual(fresh['config']['architecture'],'champion_residual_v2')
            initial=root/'start/checkpoint_latest.pt'
            direct=run('direct',10,['--resume',str(initial)])
            run('split',7,['--resume',str(initial)])
            resumed=run('resumed',10,['--resume',str(root/'split/checkpoint_latest.pt')])
            for key in ('online','target'):
                for k,v in direct[key].items():self.assertTrue(torch.equal(v,resumed[key][k]),k)
            np.testing.assert_array_equal(direct['replay']['priorities'],resumed['replay']['priorities'])
            config=root/'wrong.json';config.write_text(json.dumps(SMALL|{'film_bound':.2}))
            with self.assertRaises(ValueError):run('bad',5,['--resume',str(initial),'--model-config',str(config)])
            clean=copy.deepcopy(fresh);clean['pool']=[];clean['opponent']=None
            clean['config'].update(self_play_every=0,self_play_probability=0)
            branch_checkpoint(clean,1e-5,seed=123)
            bad=copy.deepcopy(clean);bad['model_config']['film_bound']=.2
            with self.assertRaises(ValueError):branch_checkpoint(clean,1e-5,donor=bad)
            broken=root/'missing.pth';payload=torch.load(migrated,weights_only=True);payload.pop('model_config');torch.save(payload,broken)
            with self.assertRaises(ValueError):load_multiplayer_weights(broken)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_residual_forward_and_update(self):
        m=build_model(4,'champion_residual_v2',SMALL|dict(encoding='mask',cross_attention=True)).to('cuda')
        m.reset_optimizer();x=inputs(device='cuda');before={k:v.clone() for k,v in m.base.state_dict().items()}
        self.assertTrue(torch.equal(m(*x),m.base(*x)))
        for _ in range(3):
            m.optimizer.zero_grad();loss=m(*x).square().mean();loss.backward();m.optimizer.step()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.base.state_dict().items()))
