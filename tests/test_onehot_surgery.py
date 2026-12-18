import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from tetris_ai.model import MultiplayerCNN,load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch,scalar_features
from tetris_ai.onehot_surgery import convert_weights,convert_full,EXPANDED
from tetris_ai.dqn_pbt import branch_checkpoint
from rl.run_train import train,parser,save_weights


class OneHotSurgeryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_equivalence_all_piece_slots_sentinels_and_context(self):
        torch.manual_seed(17)
        for version in (4,5):
            old=MultiplayerCNN(version,'classic');new=MultiplayerCNN(version,'classic_onehot')
            new.load_state_dict(convert_weights(old.state_dict(),version))
            boards=torch.randint(0,2,(72,1,20,10)).float()
            scalars=torch.randn(72,scalar_features(version));actions=torch.randn(72,5)
            for slot in range(7):scalars[:,slot]=(torch.arange(72)+slot)%8-1
            actions[:,3]=torch.arange(72)%8-1
            with torch.no_grad():
                torch.testing.assert_close(old(boards,scalars,actions),new(boards,scalars,actions),rtol=1e-5,atol=1e-6)
            self.assertEqual(new.scalar_feature_dim,scalar_features(version))
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'weights.pth';save_weights(path,new);loaded=load_multiplayer_weights(path)
                self.assertEqual(loaded.architecture,'classic_onehot')
                with torch.no_grad():torch.testing.assert_close(new(boards,scalars,actions),loaded(boards,scalars,actions))

    def test_full_state_conversion_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=parser().parse_args(['--output',str(root/'source'),'--steps','8','--warmup','2','--batch-size','2',
                '--train-every','1','--memory','16','--device','cpu','--threads','1','--self-play-every','0',
                '--self-play-probability','0','--eval-every','0','--save-every','0'])
            with contextlib.redirect_stdout(io.StringIO()):train(args)
            old=torch.load(root/'source/checkpoint_latest.pt',weights_only=False)
            new=convert_full(old)
            self.assertIs(new['replay'],old['replay'])
            self.assertTrue(torch.equal(new['torch_rng'],old['torch_rng']))
            self.assertEqual(new['env'].rng.getstate(),old['env'].rng.getstate())
            names=[n for n,_ in MultiplayerCNN().named_parameters()]
            ids=old['optimizer']['param_groups'][0]['params']
            for name,index in zip(names,ids):
                if name in EXPANDED:self.assertNotIn(index,new['optimizer']['state'])
                elif index in old['optimizer']['state']:
                    for key,value in old['optimizer']['state'][index].items():
                        self.assertTrue(torch.equal(value,new['optimizer']['state'][index][key]))
            target_old=MultiplayerCNN();target_old.load_state_dict(old['target'])
            target_new=MultiplayerCNN(4,'classic_onehot');target_new.load_state_dict(new['target'])
            states=[v[0] for v in old['candidates'].values()]
            np.testing.assert_allclose(target_old.batch_predict(states),target_new.batch_predict(states),rtol=1e-5,atol=1e-6)
            with self.assertRaises(ValueError):branch_checkpoint(new,1e-5,donor=old)
            self.assertEqual(branch_checkpoint(new,1e-5,seed=12)['architecture'],'classic_onehot')
            torch.save(new,root/'converted.pt')
            def run(name,steps,source):
                args=parser().parse_args(['--output',str(root/name),'--resume',str(source),'--steps',str(steps),
                                         '--device','cpu','--threads','1','--save-every','0'])
                with contextlib.redirect_stdout(io.StringIO()):train(args)
                return torch.load(root/name/'checkpoint_latest.pt',weights_only=False)
            direct=run('direct',16,root/'converted.pt');run('split',12,root/'converted.pt')
            resumed=run('resumed',16,root/'split/checkpoint_latest.pt')
            for key in ['online','target']:
                for name,value in direct[key].items():self.assertTrue(torch.equal(value,resumed[key][name]))
            np.testing.assert_array_equal(direct['replay']['priorities'],resumed['replay']['priorities'])
            with self.assertRaisesRegex(ValueError,'architecture'):
                train(parser().parse_args(['--resume',str(root/'converted.pt'),'--architecture','classic']))


if __name__=='__main__':unittest.main()
