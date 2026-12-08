"""Calibration-guided projection pruning; never change normalized trunk widths."""
import math
import torch
from .model import build_model


def dimensions(model):
    return dict(base_projection=model.base.fc_conv.out_features,
        base_value_hidden=model.base.fc_V[0].out_features,base_action_hidden=model.base.fc_A[0].out_features,
        delta_hidden=model.delta.q.in_features,compression=model.delta.compress[2].out_channels,
        column_channels=model.delta.column.out_channels,row_channels=model.delta.row.out_channels)


def outgoing_importance(model):
    sizes=dimensions(model);projection=sizes['base_projection']
    result=dict(base_projection=model.base.fc_V[0].weight[:,:projection].detach().abs().sum(0)+model.base.fc_A[0].weight[:,:projection].detach().abs().sum(0),
        base_value_hidden=model.base.fc_V[2].weight.detach().abs().sum(0),
        base_action_hidden=model.base.fc_A[2].weight.detach().abs().sum(0),
        delta_hidden=model.delta.q.weight.detach().abs().sum(0))
    offset=0;weight=model.delta.shared[0].weight.detach()
    for name,span in [('compression',200),('column_channels',10),('row_channels',20)]:
        n=sizes[name];result[name]=weight[:,offset:offset+n*span].reshape(weight.shape[0],n,span).abs().sum((0,2));offset+=n*span
    return {k:v.cpu().double() for k,v in result.items()}


class ActivationImportance:
    """Mean absolute post-activation contribution times downstream L1 weight.

    This is a ranking heuristic, not a guarantee of safe removal. No gradients or
    labels are used. Candidate-rich positions contribute more samples.
    """
    def __init__(self,model):
        self.model=model;self.sizes=dimensions(model);self.sums={k:torch.zeros(v,dtype=torch.float64) for k,v in self.sizes.items()}
        self.counts={k:0 for k in self.sizes};self.handles=[]

    def add(self,key,values):
        values=values.detach().double()
        self.sums[key]+=values.abs().sum(0).cpu();self.counts[key]+=values.shape[0]

    def __enter__(self):
        def hook(key):
            return lambda module,inputs:self.add(key,inputs[0][:,:self.sizes[key]])
        for module,key in [(self.model.base.fc_V[0],'base_projection'),(self.model.base.fc_V[2],'base_value_hidden'),
                           (self.model.base.fc_A[2],'base_action_hidden'),(self.model.delta.q,'delta_hidden')]:
            self.handles.append(module.register_forward_pre_hook(hook(key)))
        def spatial(module,inputs):
            x=inputs[0];offset=0
            for key,span in [('compression',200),('column_channels',10),('row_channels',20)]:
                count=self.sizes[key];values=x[:,offset:offset+count*span].reshape(-1,count,span).permute(0,2,1).reshape(-1,count)
                self.add(key,values);offset+=count*span
        self.handles.append(self.model.delta.shared[0].register_forward_pre_hook(spatial))
        return self

    def __exit__(self,*args):
        for handle in self.handles:handle.remove()

    def scores(self):
        if any(n==0 for n in self.counts.values()):raise ValueError('Run calibration forwards before scoring')
        return {k:self.sums[k]/self.counts[k]*v for k,v in outgoing_importance(self.model).items()}


def compact(model,ratio,scores=None):
    if model.architecture not in ('champion_residual_v2','combined_pruned_v1'):raise ValueError('Expected trained combined residual weights')
    if not math.isfinite(ratio) or not 0<=ratio<1:raise ValueError('Pruning ratio must be in[0,1)')
    sizes=dimensions(model);scores=outgoing_importance(model) if scores is None else scores;indices={}
    for name,size in sizes.items():
        multiple=8 if name.startswith('base_') or name=='delta_hidden' else 1
        keep=min(size,max(1,math.ceil(size*(1-ratio)/multiple)*multiple))
        values=torch.as_tensor(scores[name]).detach().cpu()
        if values.shape!=(size,) or not torch.isfinite(values).all():raise ValueError('Invalid pruning scores')
        indices[name]=torch.argsort(values,descending=True,stable=True)[:keep].sort().values
    config=dict(model.model_config)|{k:len(v) for k,v in indices.items()}
    # Construction must not perturb the caller's CPU/CUDA random streams.
    with torch.random.fork_rng(devices=[]):target=build_model(model.observation_version,'combined_pruned_v1',config)
    target.recovery_weight=model.recovery_weight
    target.base.recovery_weight=model.recovery_weight;target.delta.recovery_weight=model.recovery_weight
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    def rows(key,index):state[key]=state[key].index_select(0,index)
    def columns(key,index):state[key]=state[key].index_select(1,index)
    p=indices['base_projection'];rows('base.fc_conv.weight',p);rows('base.fc_conv.bias',p)
    for branch,name in [('fc_V','base_value_hidden'),('fc_A','base_action_hidden')]:
        prefix='base.'+branch;old_width=state[prefix+'.0.weight'].shape[1]
        columns(prefix+'.0.weight',torch.cat((p,torch.arange(sizes['base_projection'],old_width))))
        rows(prefix+'.0.weight',indices[name]);rows(prefix+'.0.bias',indices[name]);columns(prefix+'.2.weight',indices[name])
    shared_columns=[];offset=0
    for key,module,span in [('compression','compress.2',200),('column_channels','column',10),('row_channels','row',20)]:
        idx=indices[key];rows('delta.'+module+'.weight',idx);rows('delta.'+module+'.bias',idx)
        shared_columns.extend((offset+i*span+j) for i in idx.tolist() for j in range(span));offset+=sizes[key]*span
    shared_columns.extend(range(offset,offset+96));columns('delta.shared.0.weight',torch.tensor(shared_columns))
    hidden=indices['delta_hidden'];rows('delta.shared.3.weight',hidden);rows('delta.shared.3.bias',hidden);columns('delta.q.weight',hidden)
    if target.delta.aux is not None:columns('delta.aux.weight',hidden)
    target.load_state_dict(state,strict=True);target.eval()
    report=dict(requested_width_reduction=ratio,source_dimensions=sizes,target_dimensions=dimensions(target),
        kept_indices={k:v.tolist() for k,v in indices.items()},
        source_parameters=sum(p.numel() for p in model.parameters()),parameters=sum(p.numel() for p in target.parameters()),
        training='Fresh optimizer; both branches trainable. No old optimizer/replay migration.',
        unchanged='Convolution trunks, GroupNorm/LayerNorm widths, attention, piece representation, observations and rewards.')
    return target,report
