import random
import unittest
import numpy as np
from evaluation.watch_model_match import track_colors,board_pixels,playback_control,animate_placement,PIECE_COLORS,GARBAGE_COLOR
from tetris_ai.multiplayer import BattleMatch,VersusBoard,Packet
from tetris_ai.clear_counts import ClearCounts


class WatchModelMatchTests(unittest.TestCase):
    def test_beam_only_animates_selected_move(self):
        from evaluation.watch_model_match import beam_move
        from tetris_ai.bag_search import PublicBagTracker
        class Model:
            observation_version = 4
            def batch_predict(self, states, device):
                return np.arange(len(states), dtype=float)
        env = BattleMatch(seed=42)
        b = env.player
        track_colors(b)
        shown = []
        b.placement_animation = lambda board, action, seq: shown.append(action)
        tracker = PublicBagTracker(b.current_piece, b.queue)
        entries = list(env.get_next_states().items())
        index = beam_move(b, entries, Model(), tracker, 'cpu', 0, 2, 2, 3, 1)
        self.assertEqual(shown, [])
        action, (_, seq) = entries[index]
        env.step(action, seq, mode='realistic')
        self.assertEqual(shown, [action])

    def test_mcts_both_seats_track_public_queue_without_animating_search(self):
        from argparse import Namespace
        from evaluation.watch_model_match import ViewerMCTS
        class Model:
            observation_version=4
            def batch_predict(self,states,device):
                return [float(s[1][8]-.5*s[1][9]) for s in states]
        env=BattleMatch('balanced','balanced',seed=42,max_pieces=3)
        args=Namespace(search_depth=2,root_width=2,scenarios=1,simulations=1,
                       batch_size=64,search_budget_ms=None)
        track_colors(env.player);track_colors(env.enemy)
        shown=[]
        for board in (env.player,env.enemy):
            board.placement_animation=lambda board,action,seq:shown.append(action)
        left=ViewerMCTS(env.player,Model(),'cpu',args)
        right=ViewerMCTS(env.enemy,Model(),'cpu',args)
        while env.outcome is None:
            candidates=env.get_next_states()
            action=left.choose(env.player,candidates)
            env.step(action,candidates[action][1],mode='realistic',opponent_chooser=right.choose)
        self.assertEqual(left.moves,3)
        self.assertEqual(right.moves,3)
        self.assertEqual(len(shown),6)

    def test_clear_categories_are_exclusive(self):
        counts=ClearCounts()
        for lines in range(1,5):counts.record(lines,'No')
        for spin in ('T Full','T Mini'):
            for lines in range(1,4):counts.record(lines,spin)
        counts.record(0,'T Full')
        self.assertTrue(all(value==1 for value in counts.snapshot().values()))
        snapshot=counts.snapshot();snapshot['single']=99
        self.assertEqual(counts.counts['single'],1)

    def test_counts_use_resolved_engine_spin_and_ignore_search_and_preview(self):
        for spin,rotation,clears in [('No',0,1),('T Mini',0,1),('T Full',0,1),('T Full',90,3)]:
            board=VersusBoard(seed=1);track_colors(board)
            board.board=[[0]*10 for _ in range(22)]
            board.current_piece=1;board.current_rotation=rotation;board.current_pos=[3,19]
            if clears==3:
                board.board[19]=[int(x!=4) for x in range(10)]
                board.board[20]=[int(x not in (4,5)) for x in range(10)]
                board.board[21]=[int(x!=4) for x in range(10)]
            else:
                board.board[20]=[int(x not in (3,4,5)) for x in range(10)]
                board.board[19][3]=1;board.board[21][3]=1
                board.board[21 if spin=='T Mini' else 19][5]=1
            board.last_move='other' if spin=='No' else 'rotate'
            board.hard_drop([3,19],rotation)
            self.assertEqual(board.last_spin,spin)
            key=('single' if spin=='No' else 'mini_single' if spin=='T Mini' else 'tspin_triple' if clears==3 else 'tspin_single')
            self.assertEqual(board.clear_counts.counts[key],1)
            self.assertEqual(sum(board.clear_counts.counts.values()),1)
            before=board.clear_counts.snapshot()
            action,(_,seq)=next(iter(board.get_next_states().items()))
            animate_placement(board,action,seq,lambda preview:True)
            self.assertEqual(board.clear_counts.snapshot(),before)
            board.reset();self.assertEqual(sum(board.clear_counts.counts.values()),0)
            self.assertEqual(board.last_spin,'No')

    def test_animation_shows_path_and_hold_without_changing_live_board(self):
        import copy
        for use_hold in (False,True):
            board=VersusBoard(seed=4);track_colors(board)
            action,(_,sequence)=next((a,v) for a,v in board.get_next_states().items() if a[2]==use_hold and a[1]==90)
            before=copy.deepcopy(board);frames=[]
            def show(preview):
                frames.append(copy.deepcopy(preview));return True
            animate_placement(board,action,sequence,show)
            self.assertGreater(len(frames),2)
            self.assertEqual(board.board,before.board);self.assertEqual(board.queue,before.queue)
            self.assertEqual(board.piece_rng.getstate(),before.piece_rng.getstate())
            expected=copy.deepcopy(board);expected.play_moves(action,mode='realistic',move_seq=sequence)
            self.assertEqual(frames[-1].board,expected.board)
            np.testing.assert_array_equal(frames[-1].cell_colors,expected.cell_colors)
            self.assertEqual(frames[-1].held_piece,expected.held_piece)

    def test_colors_follow_lock_clear_and_garbage(self):
        board=VersusBoard(seed=1)
        board.board=[[0]*10 for _ in range(22)]
        board.board[19][0]=1
        for row in (20,21):board.board[row]=[1,1,1,1,0,0,1,1,1,1]
        track_colors(board);board.cell_colors[19,0]=3
        board.current_piece=6;board.current_rotation=0;board.current_pos=[3,20]
        board.hard_drop([3,20],0)
        self.assertEqual(board.last_lines,2);self.assertEqual(board.cell_colors[21,0],3)
        np.testing.assert_array_equal(board.cell_colors>0,np.asarray(board.board)>0)
        board.last_attack=0;board.last_lines=0;board.pending=[Packet(2,0.)]
        board.resolve_garbage(random.Random(1))
        self.assertEqual(board.cell_colors[19,0],3)
        self.assertTrue(np.all(np.isin(board.cell_colors[-2:],[0,8])))
        np.testing.assert_array_equal(board.cell_colors>0,np.asarray(board.board)>0)
        pixels=board_pixels(board)
        np.testing.assert_array_equal(pixels[17,0],PIECE_COLORS[2])
        filled=np.flatnonzero(np.asarray(board.board[-1]))[0]
        np.testing.assert_array_equal(pixels[-1,filled],GARBAGE_COLOR)

    def test_viewer_tracking_preserves_match_decisions_and_rng(self):
        plain=BattleMatch('balanced','balanced',seed=3,max_pieces=12)
        colored=BattleMatch('balanced','balanced',seed=3,max_pieces=12)
        track_colors(colored.player);track_colors(colored.enemy)
        for _ in range(10):
            a=plain.get_next_states();b=colored.get_next_states()
            self.assertEqual(list(a),list(b))
            key=list(a)[len(a)//3]
            for x,y in zip(a[key][0],b[key][0]):np.testing.assert_array_equal(x,y)
            self.assertEqual(plain.step(key,a[key][1],mode='realistic'),colored.step(key,b[key][1],mode='realistic'))
            for board in (colored.player,colored.enemy):
                np.testing.assert_array_equal(board.cell_colors>0,np.asarray(board.board)>0)
            self.assertEqual(plain.rng.getstate(),colored.rng.getstate())
            if plain.outcome:break

    def test_autoplay_toggle_and_single_step(self):
        self.assertEqual(playback_control(ord(' '),True),(False,False,False))
        self.assertEqual(playback_control(255,False),(False,False,False))
        self.assertEqual(playback_control(ord('n'),True),(False,True,False))
        self.assertEqual(playback_control(ord(' '),False),(True,False,False))
        self.assertEqual(playback_control(255,True),(True,True,False))
        self.assertTrue(playback_control(27,True)[2])


if __name__=='__main__':unittest.main()
