import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from rl.run_train import train,parser,save_checkpoint,save_weights
from tetris_ai.model import MultiplayerCNN
from tetris_ai.ranked_pbt import warm_start,audited_copy,allocation,RATES


class RankedPBTTests(unittest.TestCase):
    def test_three_two_one_and_approved_mutations(self):
        champions=[dict(name=str(i),rate=1e-5) for i in range(3)]
        for generation in range(3):
            plan=allocation(champions,generation)
            self.assertEqual([sum(a['rank']==r for a in plan) for r in (1,2,3)],[3,2,1])
            for r in (1,2,3):
                self.assertEqual(next(a for a in plan if a['rank']==r)['rate'],1e-5)
            self.assertTrue(all(a['rate'] in RATES for a in plan))

    def test_frozen_warm_start_copy_parity_and_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);weights=root/'source.pth'
            model=MultiplayerCNN(4,'classic_onehot');model.recovery_weight=1.
            save_weights(weights,model)
            config=dict(memory=16,warmup=2,batch_size=2,train_every=1,max_pieces=3,
                        teacher_probability=0.,recovery_probability=0.)
            agent,env,candidates,cfg,opponent,state=warm_start(weights,config,[str(weights)],123,1e-5)
            self.assertEqual(len(agent.memory),0)
            self.assertFalse(agent.model.optimizer.state)
            self.assertEqual(agent.epsilon,.05)
            self.assertTrue(all(torch.equal(v,agent.model.state_dict()[k]) for k,v in model.state_dict().items()))
            initial=root/'initial.pt'
            save_checkpoint(initial,agent,env,candidates,cfg,opponent=opponent,training_state=state)
            def run(name,steps,checkpoint):
                args=parser().parse_args(['--resume',str(checkpoint),'--output',str(root/name),
                    '--steps',str(steps),'--device','cpu','--threads','1','--save-every','0','--log-every','2'])
                with contextlib.redirect_stdout(io.StringIO()):train(args)
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
            donor=run('donor',8,initial)
            # Test rebase at genuine aligned phase without further training1000 placements.
            donor['step']=1000
            recipient=copy.deepcopy(donor)
            recipient['training_state']['frozen_opponents']['rng'].seed(456)
            recipient['env'].rng.seed(456)
            result,audit=audited_copy(recipient,donor,3e-6,2000)
            self.assertTrue(audit['online_exact']);self.assertTrue(audit['optimizer_moments_exact'])
            self.assertEqual(result['step'],2000)
            self.assertEqual(result['optimizer']['param_groups'][0]['lr'],3e-6)
            self.assertNotIn('episode_window',result['training_state'])
            # Teacher choice legitimately advances Python RNG once on match reset.
            self.assertTrue(torch.equal(result['torch_rng'],recipient['torch_rng']))
            self.assertNotEqual(result['training_state']['frozen_opponents']['rng'].getstate(),
                                donor['training_state']['frozen_opponents']['rng'].getstate())
            for k,v in donor['online'].items():self.assertTrue(torch.equal(v,result['online'][k]))
            # Check actual prediction equivalence, including independent deserialization.
            branch=root/'branch.pt';torch.save(result,branch)
            restored=torch.load(branch,map_location='cpu',weights_only=False)
            copied=MultiplayerCNN(4,'classic_onehot');copied.load_state_dict(restored['online'])
            original=MultiplayerCNN(4,'classic_onehot');original.load_state_dict(donor['online'])
            states=[v[0] for v in result['candidates'].values()]
            np.testing.assert_array_equal(original.batch_predict(states,'cpu'),copied.batch_predict(states,'cpu'))
            direct=run('direct',2008,branch)
            run('split',2004,branch)
            resumed=run('resumed',2008,root/'split/checkpoint_latest.pt')
            for key in ('online','target'):
                for k,v in direct[key].items():self.assertTrue(torch.equal(v,resumed[key][k]))
            np.testing.assert_array_equal(direct['replay']['priorities'],resumed['replay']['priorities'])
            self.assertEqual(direct['training_state']['frozen_opponents']['selected'],
                             resumed['training_state']['frozen_opponents']['selected'])
            self.assertEqual(len(direct['training_state']['episode_window'].episodes),
                             len(resumed['training_state']['episode_window'].episodes))
            # Fresh histories remain on disk; old per-episode raw tags are gone.
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            tags=EventAccumulator(str(root/'direct')).Reload().Tags()['scalars']
            self.assertIn('last_100_episodes/cap_fraction',tags)
            self.assertFalse(any(t.startswith(('episode/','result/','training/','reward/')) for t in tags))
            bad=copy.deepcopy(donor);bad['training_state']['frozen_opponents']['probability']=.9
            with self.assertRaises(ValueError):audited_copy(recipient,bad,1e-5,2000)
            with self.assertRaises(ValueError):audited_copy(recipient,donor,1e-4,2000)


if __name__=='__main__':unittest.main()
