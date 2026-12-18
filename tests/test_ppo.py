import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from tetris_ai.ppo import PPOModel,advantages,clipped_surrogate,update
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.evaluation import evaluate_model,summarize
from tetris_ai.model import load_multiplayer_weights
from rl.run_ppo import train,parser,save_weights


class PPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_gae_terminal_and_rollout_boundary(self):
        adv,ret=advantages([1,2,3],[.5,.4,.2],[False,True,False],4,gamma=.9,lam=.8)
        np.testing.assert_allclose(adv,[2.012,1.6,6.4],rtol=1e-6)
        np.testing.assert_allclose(ret,[2.512,2,6.6],rtol=1e-6)

    def test_clipping_both_advantage_signs(self):
        for ratio,adv in [(1.5,1.),(.5,-1.)]:
            delta=torch.tensor(np.log(ratio),requires_grad=True)
            clipped_surrogate(delta,adv).backward();self.assertEqual(delta.grad.item(),0.)
        delta=torch.tensor(-.1,requires_grad=True)
        clipped_surrogate(delta,1.).backward();self.assertLess(delta.grad.item(),0.)

    def test_policy_value_permutation_blindness_and_roundtrip(self):
        model=PPOModel()
        states=[v[0] for v in BattleMatch(seed=7).get_next_states().values()][:7]
        dist,value=model.policy_value(states,'cpu')
        other,value2=model.policy_value(list(reversed(states)),'cpu')
        torch.testing.assert_close(dist.probs,other.probs.flip(0));torch.testing.assert_close(value,value2)
        changed=[(b,s.copy(),a) for b,s,a in states]
        for b,s,a in changed:s[20:23]=[2,5,9]
        q,v=model.policy_value(changed,'cpu')
        torch.testing.assert_close(dist.probs,q.probs,rtol=0,atol=0)
        torch.testing.assert_close(value,v,rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pth';save_weights(path,model);loaded=load_multiplayer_weights(path)
            np.testing.assert_array_equal(model.batch_predict(states),loaded.batch_predict(states))
            records=evaluate_model(loaded,episodes=1,max_pieces=2,profile='balanced',opponent='balanced',verbose=False)
            self.assertIsNone(summarize(records)['opening_q_bias'])

    def test_update_and_kl_stop(self):
        model=PPOModel();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        states=[v[0] for v in BattleMatch(seed=7).get_next_states().values()][:4]
        with torch.no_grad():dist,value=model.policy_value(states,'cpu')
        rows=[dict(states=states,action=i,logp=dist.log_prob(torch.tensor(i)).item(),value=value.item(),reward=float(i),done=i==3) for i in range(4)]
        metrics=update(model,opt,rows,0.,'cpu',epochs=2,batch_size=2)
        self.assertGreater(metrics['samples_updated'],0)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        before={k:v.clone() for k,v in model.state_dict().items()}
        for row in rows:row['logp']-=10
        metrics=update(model,opt,rows,0.,'cpu',epochs=2,batch_size=2)
        self.assertEqual(metrics['early_stop'],1);self.assertEqual(metrics['samples_updated'],0)
        for k,v in before.items():self.assertTrue(torch.equal(v,model.state_dict()[k]))

    def test_exact_rollout_boundary_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(name,steps,source=None):
                args=['--output',str(root/name),'--steps',str(steps),'--rollout','4','--epochs','2',
                      '--batch-size','2','--max-pieces','2','--eval-every','0']
                if source:args+=['--resume',str(root/source/'checkpoint_latest.pt')]
                with contextlib.redirect_stdout(io.StringIO()):train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
            direct=run('direct',12);run('split',8);resumed=run('resumed',12,'split')
            for k,v in direct['model'].items():self.assertTrue(torch.equal(v,resumed['model'][k]),k)
            for k,state in direct['optimizer']['state'].items():
                for name,value in state.items():
                    if torch.is_tensor(value):self.assertTrue(torch.equal(value,resumed['optimizer']['state'][k][name]))
            self.assertEqual(direct['env'].rng.getstate(),resumed['env'].rng.getstate())
            self.assertEqual(direct['python_rng'],resumed['python_rng'])
            self.assertTrue(torch.equal(direct['torch_rng'],resumed['torch_rng']))

    def test_diagnostic_kl_is_full_distribution_average(self):
        from tools.diagnostics.diagnose_ppo_kl import rollout_kl
        class Fixed:
            def policy_value(self,states,device):
                return torch.distributions.Categorical(probs=torch.tensor(states)),torch.tensor(0.)
        rows=[dict(states=[.5,.5],old_logits=np.log(np.array([.25,.75],dtype=np.float32)),
                   action=0,logp=float(np.log(.25))),
              dict(states=[.2,.8],old_logits=np.log(np.array([.2,.8],dtype=np.float32)),
                   action=1,logp=float(np.log(.8)))]
        result=rollout_kl(Fixed(),rows,'cpu')
        expected=(.25*np.log(.5)+.75*np.log(1.5))/2
        self.assertAlmostEqual(result['exact_kl'],expected,places=6)

    def test_branch_learning_rate_preserves_state_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=parser().parse_args(['--output',str(root/'source'),'--steps','4','--rollout','4',
                                     '--epochs','1','--batch-size','2','--max-pieces','2','--eval-every','0'])
            with contextlib.redirect_stdout(io.StringIO()):train(args)
            source=root/'source/checkpoint_latest.pt'
            args=parser().parse_args(['--output',str(root/'branch'),'--steps','4','--resume',str(source),
                                     '--branch-learning-rate','1e-5'])
            with contextlib.redirect_stdout(io.StringIO()):train(args)
            before=torch.load(source,weights_only=False)
            after=torch.load(root/'branch/checkpoint_latest.pt',weights_only=False)
            self.assertEqual(after['config']['learning_rate'],1e-5)
            self.assertEqual(after['optimizer']['param_groups'][0]['lr'],1e-5)
            for k,v in before['model'].items():self.assertTrue(torch.equal(v,after['model'][k]))
            for k,state in before['optimizer']['state'].items():
                for name,value in state.items():
                    if torch.is_tensor(value):self.assertTrue(torch.equal(value,after['optimizer']['state'][k][name]))
            self.assertEqual(before['env'].rng.getstate(),after['env'].rng.getstate())
            self.assertTrue(torch.equal(before['torch_rng'],after['torch_rng']))
            args=parser().parse_args(['--output',str(root/'resumed'),'--steps','4','--resume',str(root/'branch/checkpoint_latest.pt')])
            with contextlib.redirect_stdout(io.StringIO()):train(args)
            resumed=torch.load(root/'resumed/checkpoint_latest.pt',weights_only=False)
            self.assertEqual(resumed['optimizer']['param_groups'][0]['lr'],1e-5)
            self.assertIsNone(resumed['config']['branch_learning_rate'])

    def test_diagnostic_gate_preserves_default_stop(self):
        model=PPOModel();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        states=[v[0] for v in BattleMatch(seed=7).get_next_states().values()][:4]
        with torch.no_grad():dist,value=model.policy_value(states,'cpu')
        rows=[dict(states=states,action=0,logp=dist.logits[0].item()-10,
                   value=value.item(),reward=0.,done=True)]
        before={k:v.clone() for k,v in model.state_dict().items()}
        calls=[]
        def observe(m,r,d,kl):calls.append(kl);return kl
        result=update(model,opt,rows,0.,'cpu',kl_check=observe)
        self.assertEqual(len(calls),1);self.assertEqual(result['optimizer_updates'],0)
        for k,v in before.items():self.assertTrue(torch.equal(v,model.state_dict()[k]))


if __name__=='__main__':unittest.main()
