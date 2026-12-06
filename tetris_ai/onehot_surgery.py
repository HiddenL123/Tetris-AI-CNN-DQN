"""Function-preserving numeric-piece to categorical-piece CNN conversion.

Raw observations/replay remain version4/5. Only the architecture tag changes;
one-hot expansion is internal. Empty hold and unknown piece have distinct bins,
initialized to the same old -1/6 contribution. No opponent features are removed.
"""
import copy
import torch
from .model import MultiplayerCNN
from .multiplayer import scalar_features

EXPANDED=('fc_V.0.weight','fc_A.0.weight')


def convert_weights(state,version):
    raw=scalar_features(version);old_common=256+raw;new_common=old_common+56
    converted=dict(state)
    for name in EXPANDED:
        w=state[name]
        expected=old_common+(5 if name.startswith('fc_A') else 0)
        if w.shape!=(128,expected):raise ValueError('Expected classic256/128 CNN input heads')
        new=w.new_zeros((128,new_common+(13 if name.startswith('fc_A') else 0)))
        new[:,:256]=w[:,:256]
        new[:,256:256+raw-7]=w[:,263:old_common]
        lookup=w.new_tensor([0,1,2,3,4,5,6,-1,-1])/6
        start=256+raw-7
        for slot in range(7):
            new[:,start+9*slot:start+9*(slot+1)]=w[:,256+slot:257+slot]*lookup
        if name.startswith('fc_A'):
            new[:,new_common:new_common+3]=w[:,old_common:old_common+3]
            new[:,new_common+3]=w[:,old_common+4]
            new[:,new_common+4:new_common+13]=w[:,old_common+3:old_common+4]*lookup
        converted[name]=new
    return converted


def convert_full(checkpoint):
    if checkpoint.get('format_version') not in (4,5) or checkpoint.get('architecture','classic')!='classic':
        raise ValueError('Surgery requires a classic version4/5 DQN full checkpoint')
    if checkpoint.get('pool') or checkpoint.get('opponent') is not None or checkpoint['training_state'].get('frozen_opponents'):
        raise ValueError('This surgery supports the selected heuristic-only checkpoints')
    version=checkpoint['format_version']
    result=dict(checkpoint)
    result['online']=convert_weights(checkpoint['online'],version)
    result['target']=convert_weights(checkpoint['target'],version)
    result['architecture']='classic_onehot'
    result['config']=copy.deepcopy(checkpoint['config']);result['config']['architecture']='classic_onehot'
    result['training_state']=copy.deepcopy(checkpoint['training_state'])
    result['optimizer']=copy.deepcopy(checkpoint['optimizer'])
    # Same named-parameter order, with only two parameter shapes expanded.
    model=MultiplayerCNN(version,'classic')
    names=[name for name,_ in model.named_parameters()]
    groups=result['optimizer']['param_groups']
    if len(groups)!=1 or len(groups[0]['params'])!=len(names):raise ValueError('Unsupported optimizer parameter layout')
    mapping=dict(zip(names,groups[0]['params']))
    for name in EXPANDED:result['optimizer']['state'].pop(mapping[name],None)
    result['surgery']=dict(kind='classic_to_classic_onehot',optimizer_reset=list(EXPANDED),
        note='Initial affine function preserved; reset Adam only for expanded matrices. Replay/RNG/target/step retained.')
    return result


def convert_weight_file(checkpoint):
    if checkpoint.get('format_version') not in (4,5) or checkpoint.get('architecture','classic')!='classic':
        raise ValueError('Expected classic version4/5 weight file')
    return dict(checkpoint,architecture='classic_onehot',
                state_dict=convert_weights(checkpoint['state_dict'],checkpoint['format_version']))
