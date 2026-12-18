"""No training or optimizer steps. Synthetic positions and small state round trips."""
import copy
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from evaluation.elite_offense import pareto, report, solo
from evaluation.run_ladder import play
from rl.experiments.elite_offense import checkpoints, parser, trainer_args
from tetris_ai.elite import Opponents, bonus, check_lr, guard_optimizer, validate_pool
from tetris_ai.multiplayer import BattleMatch, VersusBoard
from tetris_ai.offense import Tracker, summarize


def heuristics():
    return [dict(name=name,probability=p,speed=1.,kind='heuristic')
            for name,p in [('balanced',.2),('aggressive',.8)]]


class PilotTests(TestCase):
    def test_optional_retention(self):
        from evaluation.elite_offense import banks
        self.assertFalse(parser().parse_args([]).curriculum_retention)
        self.assertTrue(parser().parse_args(['--curriculum-retention']).curriculum_retention)
        self.assertEqual(banks(dict(curriculum_retention=False)), {})
        with patch('evaluation.elite_offense.Bank') as bank:
            bank.return_value.refs = dict(train=range(500),validation=range(500))
            bank.return_value.controls = dict(validation=range(250))
            self.assertEqual(len(banks(dict(natural='n',external='e'))),3)

    def test_shared_games(self):
        from evaluation.elite_offense import shared_panel, PROFILES
        extra = dict(name='extra',id='2')
        cfg = dict(quick=[dict(name='alias',id='1'),extra],elo_seed=7,quick_cap=1000)
        matches = [dict(opponent='original',seed=s,profile=p,swap=b,outcome='win')
                   for s in (7,8) for p in PROFILES for b in (False,True)]
        with patch('evaluation.elite_offense.evaluate_panel',return_value=[]) as play_extra:
            games = shared_panel(None,cfg,{'original':dict(id='1')},matches)
            play_extra.assert_called_once_with(None,[extra],1,7,1000,1.,track_offense=True)
        self.assertEqual(len(games),2*len(PROFILES))
        self.assertEqual({g['seat'] for g in games},{'first','second'})
        self.assertTrue(all(g['opponent']=='alias' and g['seed']==7 for g in games))
        self.assertIn('swap',matches[0])
        with self.assertRaises(ValueError):
            shared_panel(None,cfg,{'original':dict(id='1')},matches[1:])

    def test_cli_and_fresh_resume(self):
        a = parser().parse_args([])
        self.assertFalse(a.execute)
        self.assertEqual(a.steps*a.seeds*len(a.branches),240000)
        self.assertEqual(checkpoints(11,5),[5,10,11])
        plan = dict(source='start.pth',source_hash='id',common=dict(learning_rate=1e-6,init_epsilon=.05),
                    pools=dict(heuristic=heuristics()),branches=dict(C=dict(pool='heuristic',attack_weight=.05)))
        with patch('rl.run_train.train',side_effect=AssertionError('No training')):
            first,resumed = [trainer_args(plan,'C',42,'run','state.pt',v) for v in [False,True]]
        self.assertEqual(first.elite_spec,resumed.elite_spec)
        self.assertEqual(first.init_weights,'start.pth')
        self.assertIsNone(resumed.init_weights)
        self.assertIsNone(resumed.learning_rate)
        self.assertEqual(resumed.resume,'state.pt')

    def test_lr_and_reward(self):
        for bad in (float('nan'),0,-1e-6,3.01e-6):
            with self.assertRaises(ValueError):check_lr(bad,[{'lr':bad}])
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))],lr=1e-6)
        guard_optimizer(optimizer,1e-6)
        with self.assertRaises(ValueError):check_lr(1e-6,[dict(lr=3e-6)])
        check_lr(3e-6,[dict(lr=3e-6)])
        b = VersusBoard(seed=1)
        b.enqueue(3)
        b.last_attack = b.generated = 4
        b.resolve_garbage(random.Random(2))
        self.assertEqual((b.sent,b.cancelled),(1,3))
        self.assertEqual(bonus(b,0,.05),.2)
        self.assertEqual(bonus(b,4,.05),0)
        self.assertEqual(bonus(b,0,0),0)
        b.generated += 1
        with self.assertRaises(ValueError):bonus(b,0,.05)

    def test_draws_resume_and_exposure(self):
        spec = dict(pool=heuristics(),attack_weight=0)
        state = {}
        pool = Opponents(spec,42,'cpu',state)
        env = BattleMatch(seed=102,max_pieces=1)
        for _ in range(1000):pool.select(env)
        self.assertTrue(750<state['counts']['aggressive']['started']<850)
        other = Opponents(spec,42,'cpu',copy.deepcopy(state))
        cloned = copy.deepcopy(env)
        other.select(cloned,resume=True)
        for _ in range(4):
            pool.select(env)
            other.select(cloned)
            self.assertEqual(env.style,cloned.style)
        action,(_,seq) = next(iter(env.get_next_states().items()))
        reward,done = env.step(action,seq)
        self.assertTrue(done)
        self.assertAlmostEqual(reward,env.last_reward_parts['base']+env.last_reward_parts['recovery'])
        pool.record(env,0,0,0)
        with TemporaryDirectory() as tmp:
            pool.report(Path(tmp),Mock(),1)
            row = json.loads((Path(tmp)/'exposure.json').read_text())['opponents'][env.style]
            self.assertEqual((row['transitions'],row['heuristic_decisions'],row['games']),(1,1,1))
        with self.assertRaises(ValueError):validate_pool(heuristics()[:1])
        with self.assertRaises(FileNotFoundError):
            validate_pool([dict(name='missing',path='missing-test.pth',kind='cnn',speed=1,probability=1,sha256='x')])

    def test_offense(self):
        board = VersusBoard(seed=42)
        tracker = Tracker()
        for lines,spin,chain,combo,attack in [(4,'No',1,0,4),(2,'T Full',2,1,5),
                                             (1,'T Mini',3,2,2),(0,'No',3,-1,0),(1,'No',0,0,0)]:
            board.last_lines,board.last_spin,board.back_to_back,board.combo = lines,spin,chain,combo
            board.last_attack = attack
            board.generated += attack
            board.sent += attack
            board.lines_cleared += lines
            tracker.observe(board)
        row = tracker.finish(board,5)
        summary = summarize([dict(row,outcome='capped',prediction_kind='match')])
        self.assertEqual(summary['combo_attack'],1)
        self.assertEqual(summary['b2b_attack'],2)
        self.assertEqual(summary['b2b_uptime'],.8)
        self.assertEqual(summary['max_drought'],2)
        self.assertEqual(summary['generated_app'],11/5)
        self.assertIsNone(summary['win_rate'])
        for k in ['single','tetris','full_2','mini_1']:self.assertEqual(summary[k+'_per100'],20)

    def test_full_state_serialization_without_training(self):
        from rl.run_train import save_checkpoint
        from tetris_ai.ddqn_agent import DDQNAgent
        from tetris_ai.model import build_model
        torch.set_num_threads(1)
        model = build_model(4,'classic')
        agent = DDQNAgent(model=model,device='cpu',mem_size=2,replay_start_size=2)
        for group in model.optimizer.param_groups:group['lr']=1e-6
        guard_optimizer(model.optimizer,1e-6)
        spec = dict(pool=heuristics(),attack_weight=.05)
        state = {}
        pool = Opponents(spec,42,'cpu',state)
        env = BattleMatch(seed=42)
        pool.select(env)
        candidates = env.get_next_states()
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'state.pt'
            save_checkpoint(f,agent,env,candidates,dict(elite_spec=spec),training_state=dict(elite=state))
            restored = torch.load(f,map_location='cpu',weights_only=False)
            self.assertFalse(f.with_suffix('.pt.tmp').exists())
        check_lr(1e-6,restored['optimizer']['param_groups'])
        self.assertEqual(restored['optimizer']['state'],{})
        self.assertEqual(restored['step'],0)
        self.assertFalse(restored['replay']['buffer'])
        self.assertEqual(list(restored['candidates']),list(candidates))
        other = Opponents(spec,42,'cpu',restored['training_state']['elite'])
        other.select(restored['env'],resume=True)
        self.assertEqual(other.state['rng'].getstate(),state['rng'].getstate())
        self.assertEqual(restored['env'].style,env.style)

    def test_excavation_and_swapped_moves(self):
        board = VersusBoard(seed=10)
        board.garbage_origin = [False]*len(board.board)
        board.board[-1] = [1]*3+[0]*4+[1]*3
        board.garbage_origin[-1] = True
        board.current_piece, board.current_rotation, board.current_pos = 0,0,[3,0]
        board.hard_drop(board.current_pos,0)
        self.assertEqual(board.last_excavated,1)
        self.assertFalse(any(board.garbage_origin))
        class Policy(torch.nn.Linear):
            recovery_weight,observation_version = 1.,4
            def batch_predict(self,states,device):return [0.]*len(states)
        policy = Policy(1,1)
        plain = play(policy,policy,'balanced',42,cap=3)
        outcome,detail = play(policy,policy,'balanced',42,cap=3,track_offense=True)
        self.assertEqual(outcome,plain[0])
        for seat,g in detail.items():
            self.assertEqual(sum(g['sizes'].values()),3)
            for k,v in plain[1][seat].items():self.assertEqual(g[k],v)
        s = solo(policy,'cpu','balanced',42,3)
        self.assertEqual((s['pieces'],s['received'],s['cancelled']),(3,0,0))

    def test_pareto_and_tables(self):
        rows = [{'frozen/elo':elo,'competitive/generated_app':app} for elo,app in
                [(1350,.31),(1200,.41),(1190,.33)]]
        pareto(rows)
        self.assertEqual([r['pareto'] for r in rows],[True,True,False])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for branch in 'ABCD':
                dst = root/branch/'seed_42/evaluation/5'
                dst.mkdir(parents=True)
                (dst/'summary.json').write_text(json.dumps(dict(competitive=dict(generated_app=.3,win_fraction_all=.5))))
            report(root)
            self.assertIn('competitive/generated_app',(root/'branch_means.csv').read_text())
            self.assertIn('interaction',(root/'matched_effects.csv').read_text())
