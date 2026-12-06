import copy
import random
import unittest
import numpy as np
import torch
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.pbt import branch_checkpoint,clearly_better,score
from scripts.run_ppo_pbt import LEARNING_RATES,initial_population,plan_exploitations


class PBTTests(unittest.TestCase):
    def test_population_has_two_independent_seeds_per_learning_rate(self):
        population=initial_population()
        self.assertEqual(len(population),6)
        for rate in LEARNING_RATES:
            members=[member for member in population if member['learning_rate']==rate]
            self.assertEqual(len(members),2)
            self.assertNotEqual(members[0]['seed'],members[1]['seed'])
        self.assertEqual(len({member['seed'] for member in population}),6)

    def test_exploitation_replaces_only_clearly_worse_bottom_half(self):
        population=initial_population()
        keys=[(seed,profile,opponent,'first')
              for seed in (88000,88001)
              for profile in ('balanced','combo','pressure')
              for opponent in ('balanced','aggressive','defensive')]
        results={}
        for member in population:
            outcomes=['loss']*len(keys)
            results[member['name']]=[
                dict(seed=seed,profile=profile,opponent=opponent,seat=seat,
                     outcome=outcome,sent=10,pieces=100)
                for (seed,profile,opponent,seat),outcome in zip(keys,outcomes)]
        donor=population[0]['name']
        for game,outcome in zip(results[donor][:3],['win']*3):
            game['outcome']=outcome

        decisions=plan_exploitations(population,results,generation=0)
        self.assertEqual(len(decisions),3)
        self.assertTrue(all(decision['donor']==donor for decision in decisions))
        self.assertTrue(all(decision['recipient']!=donor for decision in decisions))
        self.assertTrue(all(decision['learning_rate']!=population[0]['learning_rate']
                            for decision in decisions))

        for member in population:
            for game in results[member['name']]:
                game['outcome']='capped'
        self.assertEqual(plan_exploitations(population,results,generation=1),[])

    def checkpoint(self):
        model=torch.nn.Linear(2,1);optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        model(torch.ones(1,2)).sum().backward();optimizer.step()
        return dict(algorithm='ppo',format_version=1,architecture='ppo_classic',
                    model=model.state_dict(),optimizer=optimizer.state_dict(),env=BattleMatch(seed=9),
                    config=dict(seed=9,learning_rate=1e-4),step=100000,last_eval=100000,best=(.1,200,20),
                    python_rng=random.Random(9).getstate(),numpy_rng=np.random.RandomState(9).get_state(),
                    torch_rng=torch.Generator().manual_seed(9).get_state(),cuda_rng=None)

    def test_independent_reproducible_initial_streams(self):
        source=self.checkpoint();rng=source['env'].rng.getstate()
        a=branch_checkpoint(source,3e-5,seed=10);b=branch_checkpoint(source,3e-5,seed=11)
        repeat=branch_checkpoint(source,3e-5,seed=10)
        for key,value in source['model'].items():self.assertTrue(torch.equal(value,a['model'][key]))
        self.assertEqual(source['env'].rng.getstate(),rng)
        self.assertEqual(a['env'].rng.getstate(),repeat['env'].rng.getstate())
        self.assertNotEqual(a['env'].rng.getstate(),b['env'].rng.getstate())
        self.assertFalse(torch.equal(a['torch_rng'],b['torch_rng']))
        self.assertNotEqual(a['python_rng'],b['python_rng'])
        self.assertFalse(np.array_equal(a['numpy_rng'][1],b['numpy_rng'][1]))
        self.assertEqual(a['optimizer']['param_groups'][0]['lr'],3e-5)
        self.assertEqual(source['optimizer']['param_groups'][0]['lr'],1e-4)

    def test_exploit_copies_model_adam_but_keeps_recipient_streams(self):
        source=self.checkpoint()
        recipient=branch_checkpoint(source,1e-5,seed=10)
        donor=branch_checkpoint(source,3e-5,seed=11)
        for value in donor['model'].values():value.add_(1)
        for state in donor['optimizer']['state'].values():state['exp_avg'].add_(3)
        recipient['step']=110000
        expected_env=copy.deepcopy(recipient['env']);expected_env.reset()
        result=branch_checkpoint(recipient,2.4e-5,donor=donor)
        self.assertEqual(result['step'],110000)
        self.assertEqual(result['best'],recipient['best'])
        self.assertEqual(result['last_eval'],recipient['last_eval'])
        self.assertEqual(result['python_rng'],recipient['python_rng'])
        np.testing.assert_array_equal(result['numpy_rng'][1],recipient['numpy_rng'][1])
        self.assertTrue(torch.equal(result['torch_rng'],recipient['torch_rng']))
        self.assertEqual(result['env'].rng.getstate(),expected_env.rng.getstate())
        self.assertEqual(result['env'].pieces,0)
        for key,value in donor['model'].items():self.assertTrue(torch.equal(value,result['model'][key]))
        for key,state in donor['optimizer']['state'].items():
            for name,value in state.items():self.assertTrue(torch.equal(value,result['optimizer']['state'][key][name]))
        self.assertEqual(result['optimizer']['param_groups'][0]['lr'],2.4e-5)
        self.assertEqual(recipient['optimizer']['param_groups'][0]['lr'],1e-5)
        with self.assertRaises(ValueError):branch_checkpoint(recipient,1e-5,donor=donor,seed=99)

    def test_matched_gate_and_caps_not_wins(self):
        def games(outcomes):
            return [dict(seed=i,profile='balanced',opponent='balanced',seat='first',
                         outcome=o,sent=10,pieces=100) for i,o in enumerate(outcomes)]
        weak=games(['loss']*6)
        caps=games(['capped']*6)
        stronger=games(['win']*3+['loss']*3)
        self.assertFalse(clearly_better(caps,weak))
        self.assertEqual(score(caps)[0],0)
        self.assertTrue(clearly_better(stronger,weak))
        self.assertFalse(clearly_better(games(['win']*2+['loss']*4),weak))
        stronger[0]['seed']=123
        with self.assertRaises(ValueError):clearly_better(stronger,weak)


if __name__=='__main__':unittest.main()
