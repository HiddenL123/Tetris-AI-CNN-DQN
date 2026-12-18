import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from rl.run_train import parser,train,save_weights
from tetris_ai.model import MultiplayerCNN,load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.frozen_opponents import FrozenOpponents


class ResidualArchitectureTests(unittest.TestCase):
    architecture = "residual_context"
    def test_inference_roundtrip_gradients_and_frozen_opponents(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for version in (4,5):
                model=MultiplayerCNN(version,self.architecture)
                states=[v[0] for v in list(BattleMatch(seed=3,observation_version=version).get_next_states().values())[:3]]
                expected=model.batch_predict(states)
                individual=[model.batch_predict([s])[0] for s in states]
                np.testing.assert_allclose(expected,individual,atol=1e-6)
                path=Path(tmp)/f'residual{version}.pth';save_weights(path,model);paths.append(str(path))
                loaded=load_multiplayer_weights(path)
                self.assertEqual(loaded.architecture,self.architecture)
                np.testing.assert_array_equal(expected,loaded.batch_predict(states))
                board=torch.tensor(np.asarray([s[0] for s in states]),dtype=torch.float32).unsqueeze(1)
                scalars=torch.tensor(np.asarray([s[1] for s in states]));actions=torch.tensor(np.asarray([s[2] for s in states]))
                model(board,scalars,actions).square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            pool=FrozenOpponents.from_config(dict(probability=1.,models=paths), 'cpu')
            self.assertTrue(all(m.architecture==self.architecture for m in pool.models))

    def test_resume_preserves_architecture_and_rejects_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(name,steps,source=None):
                args=['--steps',str(steps),'--output',str(root/name),'--device','cpu','--threads','1',
                    '--memory','8','--warmup','2','--batch-size','2','--train-every','1','--max-pieces','2',
                    '--self-play-every','0','--self-play-probability','0']
                args+=['--resume',str(root/source/'checkpoint_latest.pt')] if source else ['--architecture',self.architecture]
                with contextlib.redirect_stdout(io.StringIO()):train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
            direct=run('direct',8);run('split',4);resumed=run('resumed',8,'split')
            self.assertEqual(resumed['architecture'],self.architecture)
            for group in ('online','target'):
                for key in direct[group]:self.assertTrue(torch.equal(direct[group][key],resumed[group][key]))
            for key,state in direct['optimizer']['state'].items():
                for name,value in state.items():
                    if torch.is_tensor(value):self.assertTrue(torch.equal(value,resumed['optimizer']['state'][key][name]))
            with self.assertRaisesRegex(ValueError,'architecture'):
                train(parser().parse_args(['--resume',str(root/'split/checkpoint_latest.pt'),'--architecture','classic']))


class SmallArchitectureTests(ResidualArchitectureTests):
    architecture = "classic_small"


class OneHotArchitectureTests(ResidualArchitectureTests):
    architecture = "blind_onehot"


class MaskArchitectureTests(ResidualArchitectureTests):
    architecture = "blind_piece_mask"


if __name__=="__main__":unittest.main()
