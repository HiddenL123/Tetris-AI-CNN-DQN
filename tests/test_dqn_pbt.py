import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from rl.run_train import train,parser
from tetris_ai.dqn_pbt import branch_checkpoint
from rl.pbt.run_dqn_pbt import prune_checkpoint


class DQNPBTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        args=parser().parse_args(['--output',str(cls.root/'source'),'--steps','8','--warmup','2',
            '--batch-size','2','--train-every','1','--memory','16','--device','cpu','--threads','1',
            '--self-play-every','0','--self-play-probability','0','--eval-every','0','--save-every','0'])
        with contextlib.redirect_stdout(io.StringIO()):train(args)
        cls.source=torch.load(cls.root/'source/checkpoint_latest.pt',map_location='cpu',weights_only=False)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_exploit_transfers_targets_adam_replay_and_keeps_streams(self):
        recipient=branch_checkpoint(self.source,1e-5,seed=123)
        donor=copy.deepcopy(branch_checkpoint(self.source,3e-5,seed=456))
        for value in donor['online'].values():
            if value.is_floating_point():value.add_(.01)
        for value in donor['target'].values():
            if value.is_floating_point():value.add_(.02)
        for state in donor['optimizer']['state'].values():state['exp_avg'].add_(.03)
        donor['replay']['priorities'][0]=7.
        result=branch_checkpoint(recipient,2e-5,donor=donor)
        for key in ['online','target']:
            for name,value in donor[key].items():self.assertTrue(torch.equal(value,result[key][name]))
        for key,state in donor['optimizer']['state'].items():
            for name,value in state.items():self.assertTrue(torch.equal(value,result['optimizer']['state'][key][name]))
        np.testing.assert_array_equal(result['replay']['priorities'],donor['replay']['priorities'])
        self.assertIs(result['replay']['buffer'],donor['replay']['buffer'])
        self.assertEqual(result['replay']['pos'],donor['replay']['pos'])
        self.assertEqual(result['epsilon_val'],donor['epsilon_val'])
        self.assertEqual(result['step'],donor['step'])
        self.assertTrue(torch.equal(result['torch_rng'],recipient['torch_rng']))
        np.testing.assert_array_equal(result['numpy_rng'][1],recipient['numpy_rng'][1])
        self.assertEqual(result['optimizer']['param_groups'][0]['lr'],2e-5)
        self.assertEqual(donor['optimizer']['param_groups'][0]['lr'],3e-5)
        self.assertEqual(recipient['optimizer']['param_groups'][0]['lr'],1e-5)
        expected=copy.deepcopy(recipient['env']);expected.reset()
        self.assertEqual(expected.rng.getstate(),result['env'].rng.getstate())
        self.assertEqual(list(result['candidates']),list(result['env'].get_next_states()))
        self.assertEqual(result['training_state']['episode_teacher_moves'],0)
        donor['step']+=1
        with self.assertRaises(ValueError):branch_checkpoint(recipient,2e-5,donor=donor)

    def test_seed_diversity_and_exact_resume_of_branched_state(self):
        a=branch_checkpoint(self.source,3e-5,seed=123)
        b=branch_checkpoint(self.source,3e-5,seed=456)
        self.assertNotEqual(a['env'].rng.getstate(),b['env'].rng.getstate())
        self.assertFalse(torch.equal(a['torch_rng'],b['torch_rng']))
        initial=self.root/'initial.pt';torch.save(a,initial)
        def run(name,steps,path):
            args=parser().parse_args(['--output',str(self.root/name),'--resume',str(path),'--steps',str(steps),
                                     '--device','cpu','--threads','1','--save-every','0'])
            with contextlib.redirect_stdout(io.StringIO()):train(args)
            return torch.load(self.root/name/'checkpoint_latest.pt',weights_only=False)
        direct=run('direct',16,initial);run('split',12,initial)
        resumed=run('resumed',16,self.root/'split/checkpoint_latest.pt')
        for key in ['online','target']:
            for name,value in direct[key].items():self.assertTrue(torch.equal(value,resumed[key][name]))
        self.assertEqual(resumed['optimizer']['param_groups'][0]['lr'],3e-5)
        np.testing.assert_array_equal(direct['replay']['priorities'],resumed['replay']['priorities'])
        self.assertEqual(direct['env'].rng.getstate(),resumed['env'].rng.getstate())

    def test_pruning_only_owned_obsolete_full_states(self):
        root=self.root/'pruning';root.mkdir()
        p=root/'member/old/checkpoint_latest.pt';p.parent.mkdir(parents=True);p.write_bytes(b'old')
        prune_checkpoint(p,root);self.assertFalse(p.exists())
        with self.assertRaises(ValueError):prune_checkpoint(self.root/'source/checkpoint_latest.pt',root)
        with self.assertRaises(ValueError):prune_checkpoint(root/'champion/checkpoint_latest.pt',root)
        with self.assertRaises(ValueError):prune_checkpoint(root/'model.pth',root)


if __name__=='__main__':unittest.main()
