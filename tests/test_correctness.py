import copy
import random
import unittest
import numpy as np
import torch
from tetris_ai.tetris import Tetris
from tetris_ai.env import AdvEnv
from tetris_ai.model import DuelingDQNModel
from tetris_ai.ddqn_agent import DDQNAgent

class CorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_instances_and_hold(self):
        a, b = Tetris(), Tetris()
        self.assertEqual((len(a.board), len(b.board), Tetris.BOARD_HEIGHT), (22,22,20))
        piece = a.current_piece
        a.hold_piece()
        self.assertEqual(a.held_piece, piece)
        self.assertTrue(a.hold_used)
        a.hard_drop(a.current_pos, a.current_rotation)
        self.assertFalse(a.hold_used)


    def test_actions_have_gradients(self):
        torch.manual_seed(1)
        model = DuelingDQNModel()
        output = model(torch.zeros(2,1,20,10),torch.zeros(2,14),torch.ones(2,5))
        output.sum().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.fc_A.parameters()),0)

    def test_search_playback_parity(self):
        random.seed(42)
        env = AdvEnv()
        checked = 0
        for turn in range(8):
            states = env.get_next_states()
            for action,(state,seq) in states.items():
                fast,real = copy.deepcopy(env),copy.deepcopy(env)
                # Headless means no rendering calls at all.
                def no_render(**kwargs): raise AssertionError("unexpected render")
                real.render=no_render
                a=fast.play_moves(action,mode="fast",move_seq=seq)
                b=real.play_moves(action,mode="realistic",move_seq=seq)
                self.assertEqual(a,b,(turn,action,seq))
                self.assertEqual(fast.board,real.board,(turn,action,seq))
                np.testing.assert_array_equal(state[0],fast.board[fast.hidden_rows:])
                self.assertEqual(state[1][8], (a[0]-1)**.5 / 10**.5)
                checked+=1
            action,(_,seq)=random.choice(list(states.items()))
            _,_,done=env.play_moves(action,move_seq=seq)
            if done: env.reset()
        self.assertGreater(checked,100)

    def test_hidden_rows_not_observed(self):
        env = AdvEnv()
        action = (-1,-1,-1,-1,0)
        empty = env._get_board_props(env.board, action)
        env.board[0][0] = 1
        hidden = env._get_board_props(env.board, action)
        for left,right in zip(empty,hidden):
            np.testing.assert_array_equal(left,right)
        self.assertEqual(hidden[0].shape,(20,10))

    def test_search_does_not_consume_rng(self):
        env=AdvEnv()
        env.bag=[]
        before=random.getstate()
        env.get_next_states()
        self.assertEqual(before,random.getstate())

    def test_line_clear(self):
        env=AdvEnv()
        env.current_piece=0
        env.board[-1]=[1,1,1,0,0,0,0,1,1,1]
        states=env.get_next_states(include_hold=False)
        clears=[(action,value) for action,value in states.items() if value[0][1][8]==1]
        self.assertTrue(clears)
        action,(state,seq)=clears[0]
        score,_,done=env.play_moves(action,mode="realistic",move_seq=seq)
        self.assertEqual(score,11)
        self.assertEqual(env.lines_cleared,1)
        np.testing.assert_array_equal(state[0],env.board[2:])

    def test_double_dqn_selects_online_evaluates_target(self):
        env=AdvEnv()
        state=next(iter(env.get_next_states().values()))[0]
        first=copy.deepcopy(state); second=copy.deepcopy(state)
        first[2][0]=1; second[2][0]=2
        agent=DDQNAgent(device="cpu",mem_size=4,replay_start_size=1,discount=.5)
        # Online prefers action 1; target prefers action 2. The target must not select.
        original_forward=agent.model.forward
        agent.model.forward=lambda board, scalars, actions: (
            3.-actions[:,:1] if not torch.is_grad_enabled()
            else original_forward(board,scalars,actions))
        agent.target_model.forward=lambda board, scalars, actions: actions[:,:1]*10
        with torch.no_grad():
            prediction=original_forward(*agent.tensors([state])).item()
        agent.add_to_memory(state,[first,second],3.,False)
        _,error=agent.train(1)
        self.assertAlmostEqual(error,abs(prediction-8.),places=5)

    def test_optimizer_and_epsilon(self):
        random.seed(3)
        env=AdvEnv(); candidates=list(env.get_next_states().values())
        agent=DDQNAgent(device="cpu",mem_size=10,replay_start_size=1,
                        loaded_step=3300000)
        self.assertAlmostEqual(agent.epsilon,.0404)
        state=candidates[0][0]
        # Both terminal and nonterminal replay; batch size 1 catches scalar squeezing bugs.
        agent.add_to_memory(state,[x[0] for x in candidates[:3]],1.,False)
        before=next(agent.model.parameters()).detach().clone()
        q,td=agent.train(1)
        self.assertTrue(np.isfinite([q,td]).all())
        self.assertFalse(torch.equal(before,next(agent.model.parameters())))
        agent.add_to_memory(state,[], -10.,True)
        agent.train(2)

if __name__ == "__main__": unittest.main()
