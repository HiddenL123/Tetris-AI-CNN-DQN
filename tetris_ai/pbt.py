"""Explicit PPO population branching; no change to ordinary resume semantics."""
import copy
import math
import random
import numpy as np
import torch


def validate(checkpoint):
    if (checkpoint.get('algorithm')!='ppo' or checkpoint.get('format_version')!=1
            or checkpoint.get('architecture')!='ppo_classic'):
        raise ValueError('PBT requires a trusted classic PPO full checkpoint')


def branch_checkpoint(recipient, learning_rate, seed=None, donor=None, cuda=False):
    """Copy learner state; retain recipient streams on exploitation.

    Initial branching reseeds all streams and starts a fresh match. Exploitation
    transfers only model/Adam, keeps recipient progress/history/global RNGs,
    and starts a fresh match using the recipient environment RNG. There is no
    partially collected rollout in a saved PPO checkpoint.
    """
    validate(recipient)
    if not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError('Positive finite learning rate required')
    if donor is not None and seed is not None:
        raise ValueError('Exploitation must retain recipient random streams')
    result=copy.deepcopy(recipient)
    if donor is not None:
        validate(donor)
        if result['model'].keys()!=donor['model'].keys() or any(
                result['model'][k].shape!=donor['model'][k].shape for k in result['model']):
            raise ValueError('Incompatible donor architecture')
        result['model']=copy.deepcopy(donor['model'])
        result['optimizer']=copy.deepcopy(donor['optimizer'])
    if seed is not None:
        result['config']['seed']=seed
        result['python_rng']=random.Random(seed).getstate()
        result['numpy_rng']=np.random.RandomState(seed).get_state()
        result['torch_rng']=torch.Generator().manual_seed(seed).get_state()
        result['cuda_rng']=([torch.Generator(device=f'cuda:{i}').manual_seed(seed+i).get_state()
                            for i in range(torch.cuda.device_count())] if cuda else None)
        result['env'].rng.seed(seed)
    result['env'].reset()
    result['config']['learning_rate']=learning_rate
    result['config']['branch_learning_rate']=None
    for group in result['optimizer']['param_groups']:group['lr']=learning_rate
    return result


def game_key(game):
    return (game['seed'],game['profile'],game['opponent'],game['seat'])


def score(games):
    """Caps are not wins; use wins then losses, then attack efficiency."""
    return (sum(g['outcome']=='win' for g in games),
            -sum(g['outcome']=='loss' for g in games),
            sum(g['sent'] for g in games)/max(1,sum(g['pieces'] for g in games)))


def clearly_better(donor,recipient,margin=3):
    if not donor or len(donor)!=len(recipient):raise ValueError('Matched games required')
    if len({game_key(g) for g in donor})!=len(donor) or {game_key(g) for g in donor}!={game_key(g) for g in recipient}:
        raise ValueError('Panel keys must match uniquely')
    a,b=score(donor),score(recipient)
    # An operational replacement threshold, not a statistical significance test.
    return a[0]>=b[0]+margin and a[1]>=b[1]+margin
