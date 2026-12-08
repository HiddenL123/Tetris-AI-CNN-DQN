"""Explicit full-learning-state transfers for the heuristic-only V4 DQN pilot."""
import copy
import math
import random
import numpy as np
import torch
from .learning import UpdateMetrics


def validate(checkpoint, allow_frozen=False):
    from .model import checkpoint_model_config
    if checkpoint.get('format_version') not in (4,5) or checkpoint.get('architecture','classic') not in ('classic','classic_onehot','context_spatial_v2','champion_residual_v2','combined_pruned_v1'):
        raise ValueError('Unsupported DQN PBT architecture or observation version')
    checkpoint_model_config(checkpoint)
    for key in ['online','target','optimizer','replay','step','epsilon_val','training_state']:
        if key not in checkpoint:raise ValueError('Missing DQN state: '+key)
    frozen = checkpoint['training_state'].get('frozen_opponents')
    if (checkpoint.get('pool') or (checkpoint.get('opponent') is not None and not (allow_frozen and frozen))
            or (frozen and not allow_frozen)
            or checkpoint['config'].get('self_play_every')
            or checkpoint['config'].get('self_play_probability')):
        raise ValueError('This pilot supports the heuristic-only V4 controls')


def branch_checkpoint(recipient,rate,seed=None,donor=None,cuda=False,allow_frozen=False):
    """Build a serializable branch without duplicating the large replay in RAM.

    Large learning payloads are read-only references until serialized. Metadata,
    environment and optimizer param groups are independently copied. Neither
    input is mutated. Exploit donors must be at the same step/sync phase.
    """
    validate(recipient, allow_frozen)
    if not math.isfinite(rate) or rate<=0:raise ValueError('Positive finite rate required')
    if donor is not None:
        validate(donor, allow_frozen)
        if allow_frozen:
            def signature(c):
                f = c['training_state'].get('frozen_opponents')
                return (f['probability'], tuple(e['sha256'] for e in f['entries'])) if f else None
            if signature(recipient) != signature(donor):
                raise ValueError('Frozen opponent pools must match for PBT transfer')
        if donor.get('architecture','classic')!=recipient.get('architecture','classic'):
            raise ValueError('PBT cannot mix model architectures')
        from .model import checkpoint_model_config
        if donor['format_version']!=recipient['format_version'] or checkpoint_model_config(donor)!=checkpoint_model_config(recipient):
            raise ValueError('PBT requires matching observation version and model_config')
        if seed is not None or donor['step']!=recipient['step']:
            raise ValueError('Exploitation retains recipient RNG and requires aligned steps')
        keys=['batch_size','train_every','memory','warmup','recovery_weight','teacher_probability',
              'teacher_steps','profile','opponent','vary_rules','epsilon_decay_steps','epsilon_final_steps']
        if any(donor['config'].get(k)!=recipient['config'].get(k) for k in keys):
            raise ValueError('Incompatible learning controls')
    learning=recipient if donor is None else donor
    result=dict(recipient)
    for key in ['online','target','replay','step','epsilon_val']:result[key]=learning[key]
    result['optimizer']=dict(learning['optimizer'])
    result['optimizer']['param_groups']=copy.deepcopy(learning['optimizer']['param_groups'])
    for group in result['optimizer']['param_groups']:group['lr']=rate
    result['config']=copy.deepcopy(recipient['config'])
    result['config'].update(learning_rates=[rate],save_best_checkpoint=False)
    result['training_state']=copy.deepcopy(recipient['training_state'])
    result['training_state']['updates']=UpdateMetrics()
    result['training_state']['rewards']=UpdateMetrics()
    result['training_state'].pop('episode_window', None)
    result['env']=copy.deepcopy(recipient['env'])
    py_rng=random.Random()
    if seed is not None:
        result['config']['seed']=seed;py_rng.seed(seed)
        result['numpy_rng']=np.random.RandomState(seed).get_state()
        result['torch_rng']=torch.Generator().manual_seed(seed).get_state()
        result['cuda_rng']=([torch.Generator(device=f'cuda:{i}').manual_seed(seed+i).get_state()
                            for i in range(torch.cuda.device_count())] if cuda else None)
        result['env'].rng.seed(seed)
    else:py_rng.setstate(recipient['python_rng'])
    result['env'].reset()
    if allow_frozen and result['training_state'].get('frozen_opponents'):
        from .frozen_opponents import FrozenOpponents
        frozen = FrozenOpponents(result['training_state']['frozen_opponents'], 'cpu')
        if seed is not None:
            frozen.state['rng'].seed(seed + 1)
        active = frozen.choose(result['env'])
        result['opponent'] = active.state_dict() if active is not None else None
        result['opponent_observation_version'] = active.observation_version if active is not None else None
        result['opponent_architecture'] = active.architecture if active is not None else None
        result['opponent_model_config'] = getattr(active,'model_config',{}) if active is not None else None
        result['opponent_recovery_weight'] = active.recovery_weight if active is not None else None
    result['candidates']=result['env'].get_next_states()
    result['training_state']['teacher_episode']=py_rng.random()<result['config']['teacher_probability']
    result['training_state']['episode_teacher_moves']=0
    result['python_rng']=py_rng.getstate()
    return result
