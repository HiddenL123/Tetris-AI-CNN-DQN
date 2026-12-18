"""Explicit 3/2/1 allocation and audited full-state copies for the short pilot."""
import random
import numpy as np
import torch
from .dqn_pbt import branch_checkpoint

RATES = (3e-6, 1e-5, 3e-5)


def allocation(champions, generation=0):
    if len(champions) != 3:
        raise ValueError('Three protected champions required')
    result = []
    for rank, (champion, count) in enumerate(zip(champions, (3, 2, 1)), 1):
        rate = champion['rate']
        if rate not in RATES:
            raise ValueError('Champion learning rate outside approved range')
        alternatives = [r for r in RATES if r != rate]
        if generation % 2:
            alternatives.reverse()
        for copy_index in range(count):
            result.append(dict(slot=len(result)+1, rank=rank, champion=champion,
                               rate=rate if copy_index == 0 else alternatives[copy_index-1]))
    return result


def audited_copy(recipient, donor, rate, step, seed=None):
    """Archive donors may be older; preserve target sync phase, optimizer age and replay.

    Pilot steps measure new placements, epsilon is constant. All copy boundaries
    are multiples of the unchanged 1000-placement target-sync period.
    """
    if step % 1000 or donor['step'] % 1000 or recipient['step'] % 1000:
        raise ValueError('Archive copies require aligned target-sync phases')
    if rate not in RATES or any(v != .05 for _,v in donor['epsilon_val']):
        raise ValueError('Pilot requires approved rate and constant mature epsilon')
    if seed is not None:
        result = branch_checkpoint(donor, rate, seed=seed, allow_frozen=True)
    else:
        aligned = dict(recipient, step=donor['step'])
        result = branch_checkpoint(aligned, rate, donor=donor, allow_frozen=True)
    result['step'] = step
    for key in ('online', 'target'):
        if any(not torch.equal(v, result[key][k]) for k,v in donor[key].items()):
            raise AssertionError('Copy altered ' + key)
    if result['optimizer']['state'] is not donor['optimizer']['state']:
        raise AssertionError('Optimizer moments were not transferred exactly')
    if result['replay'] is not donor['replay']:
        raise AssertionError('Replay was not transferred exactly')
    # Reset validation history rather than attributing recipient results to donor weights.
    for key in list(result['training_state']):
        if key.startswith('best_') or key == 'last_validation_step':
            result['training_state'].pop(key)
    audit = dict(donor_step=donor['step'], population_step=step, learning_rate=rate,
                 online_exact=True, target_exact=True, optimizer_moments_exact=True, replay_exact=True,
                 streams='fresh seeded' if seed is not None else 'recipient retained',
                 logging_window_reset=True, target_sync_phase_preserved=True)
    return result, audit


def warm_start(weights, config, opponents, seed, rate):
    """Weights-only restart: no historical replay, Adam moments or target lag implied."""
    from rl.run_train import parser
    from .ddqn_agent import DDQNAgent
    from .model import build_model,checkpoint_model_config
    from .multiplayer import BattleMatch
    from .frozen_opponents import FrozenOpponents
    from .learning import UpdateMetrics
    args = parser().parse_args([])
    keys = ('memory','warmup','batch_size','train_every','candidate_batch_size','profile','opponent',
            'max_pieces','player_pps','vary_rules','recovery_weight','recovery_probability',
            'teacher_probability','teacher_steps','epsilon_decay_steps','epsilon_final_steps')
    for key in keys:
        if key in config:
            setattr(args, key, config[key])
    payload=torch.load(weights,map_location='cpu',weights_only=True)
    if payload.get('format_version') not in (4,5) or payload.get('algorithm')=='ppo':
        raise ValueError('Warm-start requires version4/5 DQN weights')
    args.seed=seed; args.architecture=payload.get('architecture','classic');args.observation_version=payload['format_version']
    args.model_config=checkpoint_model_config(payload)
    if payload['recovery_weight']!=args.recovery_weight:
        raise ValueError('Warm-start reward/potential configuration must match source weights')
    args.self_play_every=0; args.self_play_probability=0.; args.eval_every=0
    args.save_best_checkpoint=False; args.episode_window=100
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    agent = DDQNAgent(model=build_model(args.observation_version,args.architecture,args.model_config), device='cpu', mem_size=args.memory,
                      replay_start_size=args.warmup, discount=.99, update_target_every=1000,
                      candidate_batch_size=args.candidate_batch_size, epsilon_val=[(0,.05),(1000000,.05)])
    agent.model.load_state_dict(payload['state_dict'])
    agent.target_model.load_state_dict(agent.model.state_dict())
    agent.model.recovery_weight=args.recovery_weight
    for group in agent.model.optimizer.param_groups:
        group['lr']=rate
    args.learning_rates=[rate]
    env = BattleMatch(profile=args.profile, opponent=args.opponent, seed=seed, max_pieces=args.max_pieces,
                      player_pps=args.player_pps, vary=args.vary_rules, recovery_weight=args.recovery_weight,
                      recovery_probability=args.recovery_probability, discount=.99, observation_version=args.observation_version)
    frozen = FrozenOpponents.from_config(dict(probability=.25,models=opponents,seed=seed+1), 'cpu')
    opponent = frozen.choose(env)
    state = dict(updates=UpdateMetrics(), rewards=UpdateMetrics(), teacher_episode=random.random()<args.teacher_probability,
                 episode_teacher_moves=0, frozen_opponents=frozen.state,
                 warm_start=dict(weights=str(weights), fresh_optimizer=True, fresh_replay=True, target_initialized_from_online=True))
    return agent,env,env.get_next_states(),vars(args),opponent,state
