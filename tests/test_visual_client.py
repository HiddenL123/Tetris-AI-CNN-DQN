import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from tetris_ai.tetris import TETROMINOS
from external_clients.visual_client import HUES,DetectionError,observe,environment,choose,reconcile_advance


def frame(piece=1,y=2,locked=None,hold=-1,queue=(0,1,2,3,4),x=3,rotation=0):
    image=np.zeros((250,230,3),np.uint8)
    config=dict(board=[0,0,120,240],hold=[140,0,30,30],queue=[[180,40*i,30,30] for i in range(5)])
    colors=[cv2.cvtColor(np.array([[[h,255,240]]],np.uint8),cv2.COLOR_HSV2RGB)[0,0] for h in HUES]
    if locked is not None:
        for row,col in np.argwhere(locked):image[row*12:(row+1)*12,col*12:(col+1)*12]=colors[3]
    for dx,dy in TETROMINOS[piece][rotation]:
        row=y+dy-2;col=x+dx
        if row>=0:image[row*12:(row+1)*12,col*12:(col+1)*12]=colors[piece]
    for box,p in zip([config['hold'],*config['queue']],[hold,*queue]):
        x,y0,w,h=box
        if p!=-1:image[y0+5:y0+h-5,x+5:x+w-5]=colors[p]
    return image,config


class VisualClientTests(unittest.TestCase):
    def test_read_only_fall_measurement_stops_at_queue_change(self):
        from external_clients.jstris_visual import track_fall
        image,config=frame()
        env=environment(observe(image,config,np.zeros((20,10))),Mock(recovery_weight=1.,observation_version=4))
        keyboard=Mock()
        images=[image,frame(y=5)[0],frame(queue=(1,2,3,4,5))[0]]
        with patch('external_clients.jstris_visual.screenshot',side_effect=images), \
             patch('external_clients.jstris_visual.time.monotonic',side_effect=[0,0,.1,.3,.6,.7]), \
             patch('builtins.print'):
            result=track_fall(config,env,keyboard,None,3)
        self.assertEqual(result['rows_per_second'],6.)
        keyboard.tap.assert_not_called()

    def test_gravity_blocks_previously_valid_horizontal_path(self):
        import copy
        from external_clients.visual_client import same_landing
        locked=np.zeros((20,10),np.uint8)
        locked[-1,2]=1
        image,config=frame(locked=locked)
        env=environment(observe(image,config,locked),Mock(recovery_weight=1.,observation_version=4))
        predicted=copy.deepcopy(env)
        predicted.play_moves(None,mode='realistic',move_seq=['a',' '])
        self.assertTrue(same_landing(env,['a',' '],predicted))
        env.current_pos=[3,20]
        self.assertFalse(same_landing(env,['a',' '],predicted))

    def test_client_profiles_and_stop(self):
        from threading import Event
        from external_clients.jstris_visual import check_client,check_stop
        check_client('TETR.IO - Mozilla Firefox','tetrio')
        check_client('Jstris','jstris')
        for name in ('TETR.IO','Editor - Jstris','JstrisFake'):
            with self.assertRaises(DetectionError):check_client(name,'jstris')
        stop=Event()
        stop.set()
        with self.assertRaises(DetectionError):check_stop(stop)

    def test_repeated_falls_keep_legal_route_and_cancel_on_auto_lock(self):
        from external_clients.jstris_visual import execute_observed
        image,config=frame()
        model=Mock(recovery_weight=1.,observation_version=4)
        model.batch_predict.side_effect=lambda states,device:np.zeros(len(states))
        env=environment(observe(image,config,np.zeros((20,10))),model)
        _,sequence,predicted=choose(env,model,allow_hold=False)
        keyboard=Mock()
        metrics={}
        frames=[frame(y=row)[0] for row in (3,5,9)]
        frames.append(frame(piece=0,queue=(1,2,3,4,5))[0])
        with patch('external_clients.jstris_visual.screenshot',side_effect=frames):
            _,cancelled,_,keys=execute_observed(config,env,sequence,predicted,model,keyboard,
                                                drop_after=float('inf'),metrics=metrics)
        self.assertTrue(cancelled)
        self.assertEqual(keys,[])
        self.assertEqual(metrics,dict(fall_rows=7,model_replans=0))
        keyboard.tap.assert_not_called()
        self.assertEqual(model.batch_predict.call_count,1)

    def test_animation_retry_and_persistent_uncertainty(self):
        from external_clients.jstris_visual import movement_frame
        image,config=frame()
        env=environment(observe(image,config,np.zeros((20,10))),Mock(recovery_weight=1.,observation_version=4))
        bad=image.copy()
        bad[228:240,:12]=160
        keyboard=Mock()
        with patch('external_clients.jstris_visual.screenshot',side_effect=[bad,image]):
            self.assertEqual(movement_frame(config,env,0,0,keyboard).origin,(3,2))
        with patch('external_clients.jstris_visual.screenshot',return_value=bad):
            with self.assertRaises(DetectionError):movement_frame(config,env,0,0,keyboard)
        keyboard.tap.assert_not_called()

    def test_missed_horizontal_input_replans_from_measured_pose(self):
        from external_clients.jstris_visual import execute_observed
        image,config=frame()
        model=Mock(recovery_weight=1.,observation_version=4)
        model.batch_predict.side_effect=lambda states,device:np.zeros(len(states))
        env=environment(observe(image,config,np.zeros((20,10))),model)
        _,_,predicted=choose(env,model,allow_hold=False)
        stats={}
        with patch('external_clients.jstris_visual.screenshot',return_value=image):
            _,_,_,keys=execute_observed(config,env,['a','a',' '],predicted,model,Mock(),metrics=stats)
        self.assertEqual(keys,['a',' '])
        self.assertEqual(stats['model_replans'],1)

    def test_falling_and_rotated_piece_pose_is_reconstructed(self):
        for piece in range(7):
            for rotation in (0,90,180,270):
                image,config=frame(piece=piece,x=1,y=8,rotation=rotation)
                seen=observe(image,config,np.zeros((20,10)),piece,rotation)
                self.assertEqual(seen.origin,(1,8));self.assertEqual(seen.rotation,rotation)
                env=environment(seen,Mock(recovery_weight=1.,observation_version=4))
                self.assertEqual(env.current_pos,[1,8]);self.assertEqual(env.current_rotation,rotation)

    def test_gravity_replans_and_automatic_lock_cancels_stale_keys(self):
        from external_clients.jstris_visual import execute_observed
        image,config=frame();seen=observe(image,config,np.zeros((20,10)))
        model=Mock(recovery_weight=1.,observation_version=4)
        model.batch_predict.side_effect=lambda states,device:np.zeros(len(states))
        env=environment(seen,model)
        _,sequence,predicted=choose(env,model,allow_hold=False)
        falling,_=frame(y=7);keyboard=Mock()
        with patch('external_clients.jstris_visual.screenshot',return_value=falling):
            _,cancelled,replans,executed=execute_observed(config,env,sequence,predicted,model,keyboard)
        self.assertFalse(cancelled);self.assertEqual(replans,1);self.assertEqual(executed,[' '])
        keyboard.tap.assert_called_once_with(' ')
        advanced,_=frame(piece=0,queue=(1,2,3,4,5));keyboard.reset_mock()
        with patch('external_clients.jstris_visual.screenshot',return_value=advanced):
            _,cancelled,_,executed=execute_observed(config,env,['a',' '],predicted,model,keyboard)
        self.assertTrue(cancelled);self.assertEqual(executed,[]);keyboard.tap.assert_not_called()

    def test_stable_observation_allows_vertical_gravity_motion(self):
        from external_clients.jstris_visual import stable
        first,config=frame(y=4);second,_=frame(y=5);config['screen_size']=list(first.shape[:2])
        with patch('external_clients.jstris_visual.screenshot',side_effect=[first,second]),patch('external_clients.jstris_visual.time.sleep'):
            result=stable(config,np.zeros((20,10)),1,Mock())
        self.assertEqual(result.origin,(3,5))

    def test_wait_for_queue_advance_sends_no_repeat_commands(self):
        from external_clients.jstris_visual import wait_for_advance
        image,config=frame();config['screen_size']=list(image.shape[:2])
        seen=observe(image,config,np.zeros((20,10)))
        previous=Mock(queue=[0,1,2,3,4]);keyboard=Mock()
        result=(seen,-1,0,True)
        with patch('external_clients.jstris_visual.screenshot',return_value=image), \
             patch('external_clients.jstris_visual.read_queue',side_effect=[(0,1,2,3,4),(1,2,3,4,5),(1,2,3,4,5)]), \
             patch('external_clients.jstris_visual.reconcile_advance',return_value=result) as reconcile, \
             patch('external_clients.jstris_visual.time.sleep'):
            actual=wait_for_advance(config,previous,None,keyboard)
        self.assertIs(actual,result);self.assertEqual(reconcile.call_count,2)
        keyboard.tap.assert_not_called()

    def test_queue_advance_recovers_actual_placement_instead_of_expected_one(self):
        import copy
        image,config=frame()
        obs=observe(image,config,np.zeros((20,10)))
        model=Mock(recovery_weight=1.,observation_version=4)
        previous=environment(obs,model)
        entries=list(previous.get_next_states(include_hold=False).items())
        action,(_,sequence)=entries[0]
        predicted=copy.deepcopy(previous);predicted.play_moves(action,mode='realistic',move_seq=sequence)
        alternative=next((a,v) for a,v in entries if not np.array_equal(v[0][0],np.asarray(predicted.board[2:])))
        actual=copy.deepcopy(previous);actual.play_moves(alternative[0],mode='realistic',move_seq=alternative[1][1])
        next_queue=tuple(previous.queue[1:]+[5])
        image,config=frame(piece=previous.queue[0],y=1,locked=np.asarray(actual.board[2:]),queue=next_queue)
        seen,combo,b2b,changed=reconcile_advance(image,config,previous,predicted)
        self.assertTrue(changed);np.testing.assert_array_equal(seen.board,actual.board[2:])
        self.assertEqual((combo,b2b),(actual.combo,actual.back_to_back))
        self.assertEqual(previous.queue,list(obs.queue));self.assertEqual(sum(map(sum,previous.board)),0)
        image,config=frame(piece=previous.queue[0],y=1,locked=np.asarray(predicted.board[2:]),queue=next_queue)
        self.assertFalse(reconcile_advance(image,config,previous,predicted)[3])
        image,config=frame(queue=(6,5,4,3,2))
        with self.assertRaises(DetectionError):reconcile_advance(image,config,previous,predicted)

    def test_timing_variation_preserves_ceiling_and_independent_rng(self):
        import random
        from external_clients.jstris_visual import sample_timing
        before=random.getstate();rng=random.Random(12)
        timings=[sample_timing(rng,1.,150.,.2) for _ in range(100)]
        self.assertTrue(all(.12<=reaction<=.18 and 1.<=interval<=1.2 for reaction,interval in timings))
        self.assertGreater(len(set(timings)),1)
        other=random.Random(12)
        self.assertEqual(timings,[sample_timing(other,1.,150.,.2) for _ in range(100)])
        self.assertEqual(sample_timing(other,1.,150.,0.),(.15,1.))
        self.assertEqual(before,random.getstate())

    def test_keyboard_focus_guard_and_release_on_interrupt_without_real_input(self):
        from external_clients.jstris_visual import Keyboard
        user=Mock();user.GetForegroundWindow.return_value=42;user.GetAsyncKeyState.return_value=0
        user.SendInput.return_value=1
        config=dict(window_rect=[0,0,800,600],keys={'a':'LEFT','d':'RIGHT','q':'Z','e':'UP','c':'C',' ':'SPACE'},
                    tap_seconds=.045,gap_seconds=.06)
        with patch('external_clients.jstris_visual.title',return_value='Jstris'),patch('external_clients.jstris_visual.geometry',return_value=config['window_rect']):
            keyboard=Keyboard(user,42,config)
            user.GetForegroundWindow.return_value=43
            with self.assertRaises(DetectionError):keyboard.tap('a')
            user.SendInput.assert_not_called()
            user.GetForegroundWindow.return_value=42
            with patch.object(keyboard,'wait',side_effect=DetectionError('stop')):
                with self.assertRaises(DetectionError):keyboard.tap('a')
            self.assertEqual(user.SendInput.call_count,2) # down followed by unconditional up

    def test_piece_ids_and_partial_spawn_visible_only(self):
        for piece in range(7):
            for y in (0,1,2):
                image,config=frame(piece,y)
                obs=observe(image,config,np.zeros((20,10)),piece)
                self.assertEqual(obs.piece,piece);self.assertEqual(obs.origin,(3,y))
                self.assertEqual(obs.queue,(0,1,2,3,4));self.assertEqual(obs.hold,-1)
                self.assertEqual(int(obs.board.sum()),0)

    def test_mismatch_ghost_and_ambiguous_pixels_stop(self):
        locked=np.zeros((20,10),np.uint8);locked[19,0]=1
        image,config=frame(locked=locked)
        observe(image,config,locked)
        with self.assertRaises(DetectionError):observe(image,config,np.zeros((20,10)))
        image[228:240,:12]=0
        with self.assertRaises(DetectionError):observe(image,config,locked)
        image,config=frame();image[120:132,60:72]=[160,160,160]
        with self.assertRaises(DetectionError):observe(image,config,np.zeros((20,10)))

    def test_reconstruction_and_move_prediction_do_not_mutate_observation(self):
        image,config=frame(hold=6)
        obs=observe(image,config,np.zeros((20,10)))
        class Model:
            recovery_weight=1.;observation_version=4
            def batch_predict(self,states,device):return np.zeros(len(states))
        env=environment(obs,Model(),combo=2,b2b=1)
        self.assertEqual(env.queue,list(obs.queue));self.assertEqual(env.held_piece,6)
        self.assertEqual(env.current_pos,[3,2]);self.assertEqual(env.combo,2)
        self.assertFalse(any(any(row) for row in env.board[:2]))
        action,sequence,predicted=choose(env,Model(),allow_hold=False)
        self.assertNotIn('s',sequence);self.assertEqual(sequence[-1],' ')
        self.assertFalse(action[2]);self.assertEqual(sum(map(sum,predicted.board)),4)
        self.assertEqual(sum(map(sum,env.board)),0)
        self.assertEqual(predicted.current_piece,obs.queue[0])


class StartupTests(unittest.TestCase):
    def test_gui_start_waits_for_calibrated_focus_without_f8(self):
        from external_clients.jstris_visual import wait_for_session_window
        user=Mock()
        user.GetAsyncKeyState.return_value=0
        user.GetForegroundWindow.side_effect=[42,43]
        activity=Mock()
        config=dict(window_rect=[0,0,800,600])
        with patch('external_clients.jstris_visual.title',side_effect=['Editor','Jstris']), \
             patch('external_clients.jstris_visual.geometry',return_value=config['window_rect']), \
             patch('external_clients.jstris_visual.time.sleep'):
            self.assertEqual(wait_for_session_window(user,config,'jstris',None,activity),43)
        activity.assert_called()
        self.assertFalse(any(call.args==(0x77,) for call in user.GetAsyncKeyState.call_args_list))
        user.SendInput.assert_not_called()

    def test_gui_start_emergency_stop_sends_no_input(self):
        from external_clients.jstris_visual import wait_for_session_window
        user=Mock()
        user.GetAsyncKeyState.return_value=0x8000
        with self.assertRaisesRegex(DetectionError,'F9/Escape'):
            wait_for_session_window(user,{},'jstris',None)
        user.SendInput.assert_not_called()

    def test_initial_frame_retry_reports_uncertainty(self):
        from external_clients.jstris_visual import stable
        image,config=frame()
        config['screen_size']=list(image.shape[:2])
        bad=image.copy()
        bad[228:240,:12]=160
        activity=Mock()
        with patch('external_clients.jstris_visual.screenshot',side_effect=[bad,image,image]), \
             patch('external_clients.jstris_visual.time.sleep'):
            seen=stable(config,np.zeros((20,10)),1,Mock(),activity=activity)
        self.assertEqual(seen.piece,1)
        activity.assert_called_once()
        self.assertIn('row 20, column 1',activity.call_args.args[0])


if __name__=='__main__':unittest.main()


class SoftDropClientTests(unittest.TestCase):
    def test_full_search_opt_in(self):
        image,config=frame()
        model=Mock(recovery_weight=1.,observation_version=4)
        model.batch_predict.side_effect=lambda states,device:np.zeros(len(states))
        env=environment(observe(image,config,np.zeros((20,10))),model)
        with patch.object(env,'get_next_states',wraps=env.get_next_states) as search:
            choose(env,model,allow_hold=False,allow_soft_drop=True)
            search.assert_called_once_with(include_hold=False,allow_soft_drop=True)

    def test_measured_extra_fall_consumes_down_prefix(self):
        import copy
        from external_clients.jstris_visual import execute_observed
        image,config=frame()
        config['allow_soft_drop']=True
        model=Mock(recovery_weight=1.,observation_version=4)
        env=environment(observe(image,config,np.zeros((20,10))),model)
        path=['s','s','s','a',' ']
        predicted=copy.deepcopy(env)
        predicted.play_moves(None,mode='realistic',move_seq=path)
        # A real down tap may descend three rows instead of one.
        frames=[image,frame(y=5)[0],frame(x=2,y=5)[0]]
        keyboard=Mock()
        metrics={}
        with patch('external_clients.jstris_visual.screenshot',side_effect=frames):
            _,cancelled,_,keys=execute_observed(config,env,path,predicted,model,keyboard,metrics=metrics)
        self.assertFalse(cancelled)
        self.assertEqual(keys,['s','a',' '])
        self.assertEqual(metrics['soft_drop_rows_consumed'],2)
        self.assertEqual(metrics['soft_drop_taps'],1)
        self.assertEqual(metrics['model_replans'],0)

    def test_missed_soft_drop_is_retried_from_visible_pose(self):
        import copy
        from external_clients.jstris_visual import execute_observed
        image,config=frame()
        config['allow_soft_drop']=True
        model=Mock(recovery_weight=1.,observation_version=4)
        env=environment(observe(image,config,np.zeros((20,10))),model)
        path=['s','a',' ']
        predicted=copy.deepcopy(env)
        predicted.play_moves(None,mode='realistic',move_seq=path)
        frames=[image,image,frame(y=3)[0],frame(x=2,y=3)[0]]
        metrics={}
        with patch('external_clients.jstris_visual.screenshot',side_effect=frames):
            _,cancelled,_,keys=execute_observed(config,env,path,predicted,model,Mock(),metrics=metrics)
        self.assertFalse(cancelled)
        self.assertEqual(keys,['s','s','a',' '])
        self.assertEqual(metrics['soft_drop_retries'],1)

    def test_disabled_soft_drop_fails_before_input(self):
        from external_clients.jstris_visual import execute_observed
        image,config=frame()
        model=Mock(recovery_weight=1.,observation_version=4)
        env=environment(observe(image,config,np.zeros((20,10))),model)
        keyboard=Mock()
        with self.assertRaises(DetectionError):
            execute_observed(config,env,['s',' '],None,model,keyboard)
        keyboard.tap.assert_not_called()
