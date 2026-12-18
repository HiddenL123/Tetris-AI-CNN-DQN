import copy
import pickle
import random
import unittest
from tetris_ai.bag_search import PublicBagTracker,choose,sampled_board,blind_states
from tetris_ai.multiplayer import VersusBoard, BattleMatch
import numpy as np
from unittest.mock import patch
from tetris_ai.evaluation import evaluate_model
from tetris_ai.model import MultiplayerCNN
import torch


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][8]-.5*s[1][9]-.01*s[1][11]) for s in states]


class BagSearchTests(unittest.TestCase):
    def test_cached_and_batched_planning_match_fixed_evaluator(self):
        board=VersusBoard(seed=31,recovery_weight=1.)
        board.enqueue(2)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        def plan(**options):
            return choose(board,entries,Evaluator(),tracker,depth=3,width=2,root_width=3,
                          scenarios=2,seed=17,**options)
        original=plan()
        self.assertEqual(original,plan(reuse=True))
        self.assertEqual(original,plan(batch_size=64))
        i,info=plan(greedy_mix=1.)
        self.assertEqual(i,info['baseline'])
        with self.assertRaises(ValueError):
            plan(batch_size=-1)

    def test_mask_only_opponent_features_and_ignore_opponent_changes(self):
        board=VersusBoard(seed=4,recovery_weight=1.)
        board.enqueue(3)
        board.opponent_height=18;board.opponent_pending=9;board.opponent_rate=1.3
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        states=[v[0] for _,v in entries]
        before=pickle.dumps(states)
        masked=blind_states(states)
        self.assertEqual(pickle.dumps(states),before)
        for old,new in zip(states,masked):
            np.testing.assert_array_equal(new[1][20:23],[0,0,0])
            np.testing.assert_array_equal(new[1][:20],old[1][:20])
            np.testing.assert_array_equal(new[1][23:],old[1][23:])
        a=choose(board,entries,Evaluator(),tracker,depth=2,width=1,root_width=2,scenarios=1)
        board.opponent_height=1;board.opponent_pending=0;board.opponent_rate=5
        b=choose(board,list(board.get_next_states().items()),Evaluator(),tracker,depth=2,width=1,root_width=2,scenarios=1)
        self.assertEqual(a,b)
        self.assertEqual(a[1]['root_pending_lines'],3)

    def test_evaluator_replans_after_new_incoming_packet(self):
        torch.set_num_threads(1)
        model=MultiplayerCNN()
        calls=[]
        real_step=BattleMatch.step
        def step(match,*args,**kwargs):
            result=real_step(match,*args,**kwargs)
            if not result[1]:match.player.enqueue(2)
            return result
        def spy(board,entries,model,tracker,device,**kwargs):
            calls.append((board.clock,sum(p.lines for p in board.pending)))
            return choose(board,entries,model,tracker,device,**kwargs)
        with patch.object(BattleMatch,'step',step),patch('tetris_ai.bag_search.choose',spy):
            records=evaluate_model(model,episodes=1,seed=20,max_pieces=3,profile='balanced',
                opponent='balanced',verbose=False,planner=dict(depth=1,width=1,root_width=1,scenarios=1))
        self.assertEqual(len(calls),3)
        self.assertEqual(calls[0],(0.,0))
        self.assertEqual([c[0] for c in calls],[0.,1.,2.])
        self.assertGreaterEqual(calls[1][1],2)
        self.assertEqual(records[0]['planning_calls'],3)

    def test_actual_preview_shift_with_empty_and_populated_hold(self):
        board=VersusBoard(seed=12)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        for _ in range(12):
            entries=list(board.get_next_states().items())
            held=[e for e in entries if e[0][2]]
            entry=max(held or entries,key=lambda e:Evaluator().batch_predict([e[1][0]],'cpu')[0])
            action,(_,sequence)=entry
            draws=1+int(action[2] and board.held_piece==-1)
            board.play_moves(action,move_seq=sequence,mode='realistic')
            if board.game_over:break
            tracker.advance(board.queue,draws)
        self.assertGreater(board.game_step,7)

    def test_public_draw_tracking_across_hold_and_bags(self):
        rng=random.Random(6);stream=[]
        for _ in range(30):
            bag=list(range(7));rng.shuffle(bag);stream.extend(bag)
        tracker=PublicBagTracker(stream[0],stream[1:6]);cursor=6
        for draws in [1,2,1,1,2]*10:
            queue=tracker.queue[draws:]+stream[cursor:cursor+draws]
            tracker.advance(queue,draws);cursor+=draws
            sampled=tracker.sample(28,random.Random(8))
            remainder=(7-cursor%7)%7
            self.assertEqual(set(sampled[:remainder]),set(range(7))-set(stream[cursor-cursor%7:cursor]) if remainder else set())
            for i in range(remainder,len(sampled)-6,7):self.assertEqual(set(sampled[i:i+7]),set(range(7)))

    def test_search_ignores_private_state_and_preserves_live_board(self):
        board=VersusBoard(seed=4,recovery_weight=1.)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        original=pickle.dumps(board)
        selected,info=choose(board,entries,Evaluator(),tracker,depth=2,width=1,root_width=2,scenarios=2)
        self.assertEqual(pickle.dumps(board),original)
        altered=copy.deepcopy(board)
        altered.bag=list(reversed(altered.bag));altered.piece_rng=random.Random(88)
        altered.board[0]=[1]*10
        choice,other=choose(altered,entries,Evaluator(),tracker,depth=2,width=1,root_width=2,scenarios=2)
        self.assertEqual((selected,info),(choice,other))
        self.assertIn(selected,range(len(entries)))
        self.assertEqual(sampled_board(board,tracker,40,9).queue,board.queue)

    def test_deep_search_and_stale_tracker(self):
        board=VersusBoard(seed=9,recovery_weight=1.)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        index,info=choose(board,entries,Evaluator(),tracker,depth=14,width=1,root_width=1,scenarios=1)
        self.assertGreater(info['expanded'],5)
        self.assertEqual(index,info['baseline'])
        tracker.queue=[-1]*5
        with self.assertRaises(ValueError):choose(board,entries,Evaluator(),tracker)


if __name__=='__main__':unittest.main()
