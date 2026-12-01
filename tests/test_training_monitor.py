import copy
import random
import unittest
import numpy as np
import torch
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.env import AdvEnv
from tetris_ai.evaluation import evaluate_model, summarize
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch, heuristic_choice


class TrainingMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_ragged_targets_chunk_boundaries_terminal_and_empty(self):
        agent=DDQNAgent(device="cpu",model=MultiplayerCNN(),candidate_batch_size=2)
        prototype=next(iter(BattleMatch(seed=8).get_next_states().values()))[0]
        def state(value):
            result=copy.deepcopy(prototype)
            result[2][0]=value
            return result
        # Several groups cross inference chunk boundaries; ties select the first.
        agent.model.forward=lambda board, scalars, actions: -actions[:,:1]
        agent.target_model.forward=lambda board, scalars, actions: actions[:,:1]*10
        batch=[(state(0),[state(4),state(1),state(2)],3.,False,1),
               (state(0),[state(8)],-10.,True,1),
               (state(0),[],2.,False,1),
               (state(0),[state(3),state(3)],0.,False,1)]
        np.testing.assert_allclose(agent.replay_targets(batch).flatten().numpy(),
                                   [3.+.95*10,-10.,2.,.95*30],rtol=1e-6)
        def forbidden(*args):
            raise AssertionError("Terminal targets must not bootstrap")
        agent.model.forward=agent.target_model.forward=forbidden
        self.assertEqual(agent.replay_targets([batch[1]]).item(),-10.)

    def test_batched_targets_match_per_transition_reference(self):
        torch.manual_seed(8)
        agent=DDQNAgent(device="cpu",model=MultiplayerCNN(),candidate_batch_size=7)
        states=[v[0] for v in BattleMatch(seed=8).get_next_states().values()]
        batch=[(states[0],states[:11],1.,False,1),
               (states[0],states[11:17],-2.,False,1),(states[0],[],-10.,True,1)]
        expected=[]
        with torch.no_grad():
            for _, candidates, reward, done, _ in batch:
                if not done and candidates:
                    best=candidates[int(np.argmax(agent.model.batch_predict(candidates))) ]
                    reward+=agent.discount*agent.target_model(*agent.tensors([best])).item()
                expected.append(reward)
        np.testing.assert_allclose(agent.replay_targets(batch).flatten().numpy(),expected,atol=1e-5)

    def test_vectorized_features_match_original_definitions(self):
        env=AdvEnv()
        rng=np.random.default_rng(19)
        for density in (0.,.05,.2,.6,1.):
            for _ in range(10):
                board=(rng.random((22,10))<density).astype(np.uint8).tolist()
                visible, scalars, _=env._get_board_props(board,(-1,-1,-1,-1,0))
                # Independent scalar oracle; production uses NumPy reductions.
                columns = visible.T.tolist()
                heights = [len(col) - next((i for i, cell in enumerate(col) if cell == 1), len(col))
                           for col in columns]
                holes = sum(sum(cell == 0 for cell in col[len(col)-height:])
                            for col, height in zip(columns, heights))
                bumpiness = sum(abs(a-b) for a, b in zip(heights, heights[1:]))
                expected = [holes, bumpiness, sum(heights)]
                np.testing.assert_array_equal(scalars[9:12],expected)

    def test_context_cache_expires_and_matches_uncached_search(self):
        match=BattleMatch(seed=19,recovery_probability=1.,recovery_weight=1.)
        for _ in range(3):
            board=match.player
            cached=board.get_next_states()
            self.assertFalse(hasattr(board,"_candidate_context"))
            uncached=AdvEnv.get_next_states(board)
            self.assertEqual(list(cached),list(uncached))
            for action in cached:
                self.assertEqual(cached[action][1],uncached[action][1])
                for a,b in zip(cached[action][0],uncached[action][0]):
                    np.testing.assert_array_equal(a,b)
            action,(_,seq)=heuristic_choice(cached)
            match.step(action,seq)

    def test_evaluation_preserves_rng_mode_and_reports_caps(self):
        model=MultiplayerCNN().train()
        python_rng=random.getstate()
        numpy_rng=np.random.get_state()
        torch_rng=torch.get_rng_state().clone()
        results=evaluate_model(model,episodes=1,max_pieces=2,profile="balanced",
                               opponent="balanced",verbose=False)
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(),python_rng)
        np.testing.assert_array_equal(np.random.get_state()[1],numpy_rng[1])
        self.assertTrue(torch.equal(torch.get_rng_state(),torch_rng))
        summary=summarize(results)
        self.assertEqual(summary["capped"],1)
        self.assertEqual(summary["wins"],0)
        self.assertFalse(results[0]["recovery_start"])
        again=evaluate_model(model,episodes=1,max_pieces=2,profile="balanced",
                             opponent="balanced",verbose=False)
        self.assertEqual(results,again)


if __name__ == "__main__":
    unittest.main()
