import unittest
import numpy as np
import torch
from tetris_ai.linear_policy import LinearPolicy,PRESETS,theta_from_weights,weights_from_theta,update_distribution,LOW,HIGH
from tetris_ai.multiplayer import BattleMatch,heuristic_choice


class LinearPolicyTests(unittest.TestCase):
    def test_presets_match_native_heuristics_on_legal_positions(self):
        for profile in ('balanced','combo','pressure'):
            env=BattleMatch(profile,'balanced',seed=23,max_pieces=15)
            while env.outcome is None:
                candidates=env.get_next_states();entries=list(candidates.items())
                for style,weights in PRESETS.items():
                    scores=LinearPolicy(weights).batch_predict([v[0] for _,v in entries])
                    chosen=entries[int(np.argmax(scores))][0]
                    self.assertEqual(chosen,heuristic_choice(candidates,style)[0])
                action,(_,seq)=heuristic_choice(candidates)
                env.step(action,seq)

    def test_cem_scale_and_elite_direction(self):
        w=PRESETS['aggressive'];theta=theta_from_weights(w)
        np.testing.assert_allclose(weights_from_theta(theta),np.asarray(w)/w[1])
        pop=np.array([theta,theta+.1,theta+.2,theta-.1])
        scores=[(1,-2,.1),(2,-1,.1),(0,-3,.1),(1,-1,.1)]
        mean,std,elite=update_distribution(theta,np.ones(4),pop,scores,2)
        self.assertEqual(elite,[1,3])
        self.assertTrue((mean>=LOW).all() and (mean<=HIGH).all() and (std>=.15).all())
        with self.assertRaises(ValueError):weights_from_theta([float('nan')]*4)

    def test_equal_speed_swapped_play_and_caps_not_wins(self):
        from evaluation.run_champion_tournament import play,row
        models={k:LinearPolicy(v) for k,v in PRESETS.items()}
        with torch.inference_mode():
            games=[play('balanced','aggressive',models,'balanced',23,2),
                   play('aggressive','balanced',models,'balanced',23,2)]
        result=row('balanced',games)
        self.assertEqual(result['games'],2);self.assertEqual(result['caps'],2)
        self.assertEqual(result['wins'],0);self.assertIsNone(result['win_rate'])


if __name__=='__main__':unittest.main()
