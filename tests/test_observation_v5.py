"""Versioned regression cases for indistinguishable v4 battle observations."""
import copy
import random
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from tetris_ai.multiplayer import VersusBoard, BattleMatch, Packet, SCALAR_FEATURES, V5_FEATURE_NAMES
from tetris_ai.rules import PROFILES
from tetris_ai.model import MultiplayerCNN, load_multiplayer_weights
from tetris_ai.ddqn_agent import DDQNAgent


def projected(state):
    return dict(zip(V5_FEATURE_NAMES, state[1][SCALAR_FEATURES-1:-1]))


def mini_fixture(version):
    board=VersusBoard(seed=17,recovery_weight=1.,observation_version=version)
    board.current_piece=1
    board.board[21]=[1]*10
    board.board[21][4]=0
    board.board[19][3]=1
    return board


class ObservationV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mini_chain_alias_reproduced_in_v4_and_resolved_in_v5(self):
        for version in (4,5):
            board=mini_fixture(version)
            states=board.get_next_states(include_hold=False)
            keys=[((3,19),90,False,last) for last in ('rotate','other')]
            observations=[states[key][0] for key in keys]
            equal=all(np.array_equal(a,b) for a,b in zip(*observations))
            self.assertEqual(equal,version==4)
            for key in keys:
                state,seq=states[key]
                child=copy.deepcopy(board)
                child.play_moves(key,move_seq=seq,mode='realistic')
                self.assertEqual(child.last_lines,1)
                self.assertEqual(child.last_attack,0)
                self.assertEqual(child.back_to_back,int(key[-1]=='rotate'))
                if version==5:
                    extra=projected(state)
                    self.assertAlmostEqual(extra['post_b2b']*10,child.back_to_back)
                    self.assertEqual(extra['mini_clear'],int(key[-1]=='rotate'))

    def test_packet_timing_alias_reproduced_in_v4_and_resolved_in_v5(self):
        for version in (4,5):
            a=VersusBoard(PROFILES['balanced'],seed=17,observation_version=version)
            a.clock=5.
            b=copy.deepcopy(a)
            # Valid arrivals from attacks at times 4 and 5 with the 2-second delay.
            a.pending=[Packet(1,6.),Packet(9,7.)]
            b.pending=[Packet(9,6.),Packet(1,7.)]
            sa,sb=a.get_next_states(),b.get_next_states()
            self.assertEqual(list(sa),list(sb))
            for key in sa:
                equal=all(np.array_equal(x,y) for x,y in zip(sa[key][0],sb[key][0]))
                self.assertEqual(equal,version==4)
            for board,states,expected in ((a,sa,1),(b,sb,8)):
                key,(state,seq)=next(iter(states.items()))
                board.play_moves(key,move_seq=seq)
                board.clock=6.
                board.resolve_garbage(random.Random(1))
                self.assertEqual(board.last_received,expected)
                if version==5:
                    self.assertAlmostEqual(projected(state)['received_at_lock']*22,expected,places=5)

    def test_projection_matches_cancellation_caps_blocking_and_hold(self):
        checks=clears=cancelled=blocked=0
        for profile in PROFILES:
            for fixture in ('mini','tetris'):
                board=mini_fixture(5)
                board.rules=PROFILES[profile]
                board.combo=2;board.back_to_back=1;board.clock=5.
                board.pending=[Packet(3,5.),Packet(4,6.),Packet(9,7.)]
                if fixture=='tetris':
                    board.board=[[0]*10 for _ in range(22)]
                    for row in board.board[-4:]:
                        row[:]=[1,1,1,1,0,1,1,1,1,1]
                    board.current_piece=0
                for action,(state,seq) in board.get_next_states().items():
                    child=copy.deepcopy(board)
                    child.play_moves(action,move_seq=seq,mode='realistic')
                    np.testing.assert_array_equal(state[0],child.board[2:])
                    child.clock=6.
                    child.resolve_garbage(random.Random(18))
                    extra=projected(state)
                    for name,value,scale in (
                        ('post_combo',child.combo,10),('post_b2b',child.back_to_back,10),
                        ('cancelled',child.last_cancelled,22),('sent',child.last_sent,22),
                        ('received_at_lock',child.last_received,22),
                        ('pending_after_lock',sum(p.lines for p in child.pending),22)):
                        self.assertAlmostEqual(extra[name]*scale,value,places=5,msg=(profile,action,name))
                    checks+=1;clears+=int(child.last_lines>0);cancelled+=int(child.last_cancelled>0)
                    blocked+=int(child.last_lines>0 and child.rules.block_on_clear and child.last_received==0)
        self.assertGreater(checks,100)
        self.assertGreater(clears,0);self.assertGreater(cancelled,0);self.assertGreater(blocked,0)

    def test_player_and_enemy_use_actual_upcoming_lock_clock(self):
        match=BattleMatch(profile='balanced',seed=12,observation_version=5)
        match.clock=5.;match._context()
        for board,expected in ((match.player,4),(match.enemy,0)):
            board.pending=[Packet(4,6.)]
            state=next(iter(board.get_next_states().values()))[0]
            self.assertAlmostEqual(projected(state)['received_at_lock']*22,expected,places=5)

    def test_prefix_potential_hidden_rows_and_rng_preserved(self):
        old=mini_fixture(4)
        new=copy.deepcopy(old);new.observation_version=5
        rng=new.piece_rng.getstate()
        a,b=old.get_next_states(),new.get_next_states()
        self.assertEqual(list(a),list(b))
        self.assertEqual(new.piece_rng.getstate(),rng)
        for key in a:
            self.assertEqual(a[key][1],b[key][1])
            np.testing.assert_array_equal(a[key][0][0],b[key][0][0])
            np.testing.assert_array_equal(a[key][0][1][:-1],b[key][0][1][:51])
            self.assertEqual(a[key][0][1][-1],b[key][0][1][-1])
            self.assertEqual(b[key][0][1].shape,(64,))
        clean=VersusBoard(seed=9,observation_version=5,recovery_weight=1.)
        before=clean._get_board_props(clean.board,(-1,-1,-1,-1,0))
        clean.board[0][0]=1
        after=clean._get_board_props(clean.board,(-1,-1,-1,-1,0))
        for x,y in zip(before,after):np.testing.assert_array_equal(x,y)

    def test_weights_roundtrip_and_cross_version_training_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            paths={}
            for version in (4,5):
                model=MultiplayerCNN(version)
                state=next(iter(BattleMatch(seed=9,observation_version=version).get_next_states().values()))[0]
                path=Path(directory)/f'v{version}.pth';paths[version]=path
                torch.save(dict(format_version=version,state_dict=model.state_dict(),recovery_weight=1.),path)
                loaded=load_multiplayer_weights(path)
                self.assertEqual(loaded.observation_version,version)
                self.assertEqual(model.batch_predict([state]),loaded.batch_predict([state]))
            agent=DDQNAgent(model=MultiplayerCNN(5),device='cpu')
            with self.assertRaisesRegex(ValueError,'match'):agent.load_model(paths[4])
            agent.load_model(paths[5])


if __name__=='__main__':unittest.main()
