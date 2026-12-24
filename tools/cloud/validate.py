"""Read-only CPU audit of weights, Adam state, replay and anchors before migration."""
import argparse
import json
from pathlib import Path

from .bundle import resume_arguments
from .common import atomic_json, sha256


def validate(population):
    import torch
    from tetris_ai.portable_paths import normalize_paths
    from tetris_ai.az_population import load_entry
    from rl.pbt.run_az_ranked_pbt import parse_args, read_replay
    from curriculum.distillation.run_mcts_distill import load_bank
    from evaluation.evaluate_az_panel import roster
    torch.set_num_threads(1)
    state=normalize_paths(json.loads(Path(population).read_text()))
    a=parse_args(resume_arguments(state))
    result=dict(completed=state['completed'],next_round=state['completed']+1,members=[])
    for slot,item in enumerate(state['members'],1):
        model=load_entry(item['entry'],'cpu')
        if sha256(item['state'])!=item['state_sha256']:raise ValueError('Optimizer SHA mismatch')
        checkpoint=torch.load(item['state'],map_location='cpu',weights_only=True)
        if checkpoint['weight_sha256']!=item['entry']['sha256']:raise ValueError('Optimizer paired with wrong weights')
        optimizer=torch.optim.Adam(model.parameters(),lr=item['rate'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        for parameter,values in optimizer.state.items():
            for key in ('exp_avg','exp_avg_sq'):
                if values[key].shape!=parameter.shape:raise ValueError('Adam shape mismatch')
        records=[r for chunk in item['replay'] for r in chunk]
        sample=records[:1]
        pools=read_replay(sample,model.canonicalize,model.recovery_weight,a.value_target_mode)
        result['members'].append(dict(slot=slot,rate=item['rate'],optimizer_parameters=len(optimizer.state),
            replay_shards=len(records),sample_positions=sum(map(len,pools.values()))))
        del model,optimizer,checkpoint,pools
    if a.anchor_fraction:
        _,bank=load_bank(a.anchor_bank)
        result['anchor_positions']={k:len(v) for k,v in bank.items()}
    if not a.heuristics_only:
        if normalize_paths(roster())!=state['identity']['cnn']:raise ValueError('Frozen roster changed')
        result['frozen_cnn_count']=len(state['identity']['cnn'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--population',type=Path,default=Path('logs/az-v21-pbt-guide50/population.json'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=validate(a.population)
    atomic_json(a.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
