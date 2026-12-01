import copy
import random
import unittest
from dataclasses import replace
import numpy as np
import torch
from tetris_ai.rules import Rules, PROFILES
from tetris_ai.multiplayer import VersusBoard, BattleMatch, Packet, SCALAR_FEATURES, heuristic_choice
from tetris_ai.model import MultiplayerCNN
from tetris_ai.ddqn_agent import DDQNAgent

class MultiplayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_board_piece_streams_are_independent(self):
        a=BattleMatch(seed=123)
        random.seed(999)
        b=BattleMatch(seed=123)
        self.assertEqual(a.player.queue,b.player.queue)
        # Advance one opponent's bag; neither player's future sequence changes.
        for _ in range(20): a.enemy._new_round(piece_fall=False)
        for _ in range(20):
            a.player._new_round(piece_fall=False)
            b.player._new_round(piece_fall=False)
            self.assertEqual(a.player.current_piece,b.player.current_piece)
            self.assertEqual(a.player.queue,b.player.queue)

    def test_attack_tables_and_chains(self):
        r=Rules()
        self.assertEqual(r.attack(1,"No",0,0),0)
        self.assertEqual(r.attack(2,"T Full",0,0),4)
        self.assertEqual(r.attack(4,"No",2,1),6)
        self.assertEqual(r.attack(4,"No",0,0,True),10)
        self.assertEqual(r.attack(0,"T Full",5,5,True),0)
        self.assertGreater(PROFILES['combo'].attack(1,"No",1,0),r.attack(1,"No",1,0))

    def test_combo_state_and_prediction(self):
        e=VersusBoard()
        for expected_combo in (0,1,2):
            e.board=[[0]*10 for _ in range(22)]
            e.board[-1]=[1,1,1,0,0,0,0,1,1,1]
            e.current_piece=0;e.current_pos=[3,0];e.current_rotation=0
            entries=e.get_next_states(include_hold=False)
            action,(state,seq)=next((k,v) for k,v in entries.items() if v[0][1][8]==1)
            _,attack,_=e.play_moves(action,move_seq=seq)
            self.assertEqual(attack,state[1][7])
            self.assertEqual(e.combo,expected_combo)
        e.board=[[0]*10 for _ in range(22)]
        e.hard_drop(e.current_pos,e.current_rotation)
        self.assertEqual(e.combo,-1)

    def test_cancellation_and_arrival(self):
        e=VersusBoard(replace(Rules(),block_on_clear=False,receive_cap=2))
        e.pending=[Packet(3,0),Packet(4,10)]
        e.clock=2;e.last_attack=2;e.last_lines=0
        self.assertEqual(e.resolve_garbage(random.Random(1)),0)
        self.assertEqual((e.last_cancelled,e.last_received),(2,1))
        self.assertEqual([(p.lines,p.due) for p in e.pending],[(4,10)])
        self.assertEqual(sum(e.board[-1]),9)
        e.last_attack=7
        self.assertEqual(e.resolve_garbage(random.Random(1)),3)
        self.assertEqual(e.last_cancelled,4)
        self.assertFalse(e.pending)

    def test_blocking_delay_cap_and_overflow(self):
        e=VersusBoard(replace(Rules(),receive_cap=2))
        e.pending=[Packet(5,2)]
        e.clock=1;e.resolve_garbage(random.Random(0))
        self.assertEqual(e.received,0)
        e.clock=2;e.last_lines=1;e.resolve_garbage(random.Random(0))
        self.assertEqual(e.received,0)
        e.last_lines=0;e.board[0][0]=1
        e.resolve_garbage(random.Random(0))
        self.assertTrue(e.game_over)
        self.assertEqual(e.last_received,2)
        self.assertEqual(e.pending[0].lines,3)

    def test_visible_context_and_rules(self):
        e=VersusBoard();action=(-1,-1,-1,-1,0)
        a=e._get_board_props(e.board,action)
        e.board[0][0]=1
        b=e._get_board_props(e.board,action)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        self.assertEqual(a[1].shape,(SCALAR_FEATURES,))
        e.rules=PROFILES['combo'];c=e._get_board_props(e.board,action)
        self.assertFalse(np.array_equal(b[1],c[1]))
        e.pending=[Packet(5,2)];d=e._get_board_props(e.board,action)
        self.assertFalse(np.array_equal(c[1],d[1]))

    def test_spin_paths_survive_search(self):
        e=VersusBoard();e.current_piece=1
        states=e.get_next_states(include_hold=False)
        groups={}
        for pos,rot,hold,last in states:
            groups.setdefault((pos,rot),set()).add(last)
        self.assertTrue(any("rotate" in kinds and "other" in kinds for kinds in groups.values()))

    def test_match_fast_realistic_and_cap(self):
        random.seed(7)
        m=BattleMatch(profile='pressure',opponent='aggressive',seed=7,max_pieces=3)
        m.player.pending=[Packet(2,0)]
        for _ in range(3):
            action,(_,seq)=heuristic_choice(m.get_next_states())
            fast,real=copy.deepcopy(m),copy.deepcopy(m)
            rng=random.getstate()
            a=fast.step(action,seq)
            random.setstate(rng)
            b=real.step(action,seq,mode='realistic')
            self.assertEqual(a,b)
            self.assertEqual(fast.player.board,real.player.board)
            self.assertEqual(fast.enemy.board,real.enemy.board)
            self.assertEqual(fast.metrics(),real.metrics())
            m=fast
        self.assertEqual(m.outcome,'capped')
        self.assertNotEqual(m.outcome,'win')

    def test_match_wins_and_losses(self):
        for victim,expected in (("player","loss"),("enemy","win")):
            random.seed(11)
            m=BattleMatch(profile="pressure",opponent="balanced",max_pieces=20)
            board=getattr(m,victim)
            board.board[0][0]=1
            board.pending=[Packet(2,0)]
            action,(_,seq)=heuristic_choice(m.get_next_states())
            reward,done=m.step(action,seq)
            self.assertTrue(done)
            self.assertEqual(m.outcome,expected)
            self.assertLess(reward,0) if expected=="loss" else self.assertGreaterEqual(reward,10)

    def test_multiplayer_optimizer_and_terminal_replay(self):
        random.seed(2)
        m=BattleMatch(max_pieces=1)
        entries=list(m.get_next_states().items())
        action,(state,seq)=entries[0]
        reward,done=m.step(action,seq)
        self.assertTrue(done)
        self.assertEqual(m.get_next_states(),{})
        agent=DDQNAgent(model=MultiplayerCNN(),device='cpu',mem_size=4,replay_start_size=1)
        agent.add_to_memory(state,[],reward,True)
        q,td=agent.train(1)
        self.assertTrue(np.isfinite([q,td]).all())

if __name__=='__main__':unittest.main()
