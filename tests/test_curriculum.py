import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import torch
from rl.run_train import train,parser
from tetris_ai.curriculum import apply_schedule,validate_schedule
from tetris_ai.multiplayer import BattleMatch


class CurriculumTests(unittest.TestCase):
    def test_schedule_and_legal_starts(self):
        env=BattleMatch(seed=5)
        stages=validate_schedule([dict(step=5,probability=1.,min_lines=8,max_lines=8)])
        before=[r[:] for r in env.player.board]
        apply_schedule(env,stages,5)
        self.assertEqual(before,env.player.board)
        env.reset()
        self.assertEqual(env.initial_garbage,8)
        for b in (env.player,env.enemy):
            self.assertEqual(sum(map(sum,b.board)),72)
            self.assertFalse(b.game_over)
            self.assertFalse(b.pending)
        with self.assertRaises(ValueError):validate_schedule([dict(step=1,probability=2,min_lines=1,max_lines=2)])

    def test_exact_resume_with_curriculum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=root/'branch.json'
            cfg.write_text(json.dumps(dict(probability=0,models=[],recovery_curriculum=[
                dict(step=4,probability=1.,min_lines=2,max_lines=3),
                dict(step=8,probability=1.,min_lines=4,max_lines=5)])))
            def run(name,steps,source=None,branch=False):
                args=['--output',str(root/name),'--steps',str(steps),'--device','cpu','--threads','1',
                      '--memory','16','--batch-size','2','--warmup','2','--train-every','1',
                      '--max-pieces','2','--self-play-every','0','--self-play-probability','0']
                if source:args+=['--resume',str(root/source/'checkpoint_latest.pt')]
                if branch:args+=['--branch-config',str(cfg)]
                with contextlib.redirect_stdout(io.StringIO()):train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt',weights_only=False,map_location='cpu')
            run('source',4)
            direct=run('direct',12,'source',True)
            run('split',8,'source',True)
            resumed=run('resumed',12,'split')
            for group in ('online','target'):
                for key in direct[group]:self.assertTrue(torch.equal(direct[group][key],resumed[group][key]))
            self.assertEqual(direct['python_rng'],resumed['python_rng'])
            self.assertEqual(direct['env'].rng.getstate(),resumed['env'].rng.getstate())
            self.assertEqual(direct['env'].player.board,resumed['env'].player.board)
            self.assertEqual(resumed['env'].recovery_lines,(4,5))
            self.assertEqual(direct['training_state']['recovery_curriculum'],resumed['training_state']['recovery_curriculum'])


if __name__=='__main__':unittest.main()
