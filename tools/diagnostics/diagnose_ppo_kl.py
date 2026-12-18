"""One matched rollout: audit minibatch KL stops versus exact rollout KL.

No production settings are changed. The alternative checks full-rollout
KL(old policy || current policy) only when the existing minibatch gate fires.
This is a mechanistic diagnostic, not a long-training strength comparison.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from tetris_ai.ppo import PPOModel, update
from tetris_ai import native_search
from tetris_ai.evaluation import evaluate_model, summarize
from rl.run_ppo import save_weights


@torch.no_grad()
def rollout_kl(model, rows, device):
    exact=[]; sampled=[]
    for row in rows:
        dist,_=model.policy_value(row['states'],device)
        old=torch.as_tensor(row['old_logits'],device=device)
        exact.append((old.exp()*(old-dist.logits)).sum().item())
        delta=(dist.logits[row['action']]-row['logp']).item()
        sampled.append(float(np.expm1(delta)-delta))
    return dict(exact_kl=float(np.mean(exact)),sampled_kl=float(np.mean(sampled)),
                max_state_kl=float(max(exact)))


def main(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        (out/name).write_text(json.dumps(value,indent=2))
    write('status.json',dict(status='running',stage='collect',pid=os.getpid()))
    torch.set_num_threads(4 if args.device=='cuda' else 1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    native_search.set_backend('auto')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert checkpoint['algorithm']=='ppo' and checkpoint['format_version']==1
    model=PPOModel().to(args.device);model.load_state_dict(checkpoint['model']);model.eval()
    env=copy.deepcopy(checkpoint['env'])
    random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
    torch.set_rng_state(checkpoint['torch_rng'])
    if args.device=='cuda':torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    rows=[]
    for _ in range(args.rollout):
        entries=list(env.get_next_states().items());states=[v[0] for _,v in entries]
        with torch.no_grad():
            dist,value=model.policy_value(states,args.device);action=dist.sample()
            index=int(action);old_logp=dist.log_prob(action).item()
        placement,(_,sequence)=entries[index]
        reward,done=env.step(placement,sequence)
        rows.append(dict(states=states,action=index,logp=old_logp,value=value.item(),
                         old_logits=dist.logits.detach().cpu().numpy(),reward=reward,done=done))
        if done:env.reset()
    with torch.no_grad():
        bootstrap=0. if rows[-1]['done'] else model.policy_value(
            [v[0] for v in env.get_next_states().values()],args.device)[1].item()
    numpy_state=np.random.get_state()
    write('protocol.json',dict(source=args.checkpoint,source_step=checkpoint['step'],
        rollout=len(rows),epochs=checkpoint['config']['epochs'],batch_size=checkpoint['config']['batch_size'],
        seed=args.seed,episodes=args.episodes,cap=args.cap,
        interpretation='Matched fixed rollout and optimizer; exact full-action rollout KL on minibatch triggers only. '
                       'One update cycle; no claim about long-run competency. Fresh evaluation seeds become inspected.'))
    report={}
    for arm in ['baseline','minibatch','full_on_trigger']:
        write('status.json',dict(status='running',stage=arm,pid=os.getpid()))
        model.load_state_dict(checkpoint['model']);model.train()
        opt=torch.optim.Adam(model.parameters(),lr=checkpoint['config']['learning_rate'],eps=1e-5)
        opt.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
        np.random.set_state(numpy_state)
        probes=[]
        def gate(current,data,device,batch_kl):
            measurement=rollout_kl(current,data,device)
            measurement['trigger_batch_kl']=batch_kl;probes.append(measurement)
            print(arm,'gate',measurement,flush=True)
            return batch_kl if arm=='minibatch' else measurement['exact_kl']
        started=time.perf_counter()
        metrics={}
        if arm!='baseline':
            cfg=checkpoint['config']
            metrics=update(model,opt,rows,bootstrap,args.device,epochs=cfg['epochs'],
                           batch_size=cfg['batch_size'],clip=cfg['clip'],target_kl=cfg['target_kl'],kl_check=gate)
        elapsed=time.perf_counter()-started
        final_kl=rollout_kl(model,rows,args.device)
        save_weights(out/f'{arm}.pth',model)
        model.eval()
        games=evaluate_model(model,episodes=args.episodes,seed=args.seed,max_pieces=args.cap,
                             profile='all',opponent='all',verbose=False)
        groups={}
        for game in games:groups.setdefault(game['opponent']+'/'+game['profile'],[]).append(game)
        report[arm]=dict(metrics=metrics,probes=probes,final_kl=final_kl,update_seconds=elapsed,
                         summary=summarize(games),groups={k:summarize(v) for k,v in groups.items()},games=games)
        write('results.json',report)
        print(arm,metrics,report[arm]['summary'],flush=True)
    write('status.json',dict(status='complete',stage='complete',pid=os.getpid()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--rollout',type=int,default=512)
    parser.add_argument('--episodes',type=int,default=2)
    parser.add_argument('--cap',type=int,default=300)
    parser.add_argument('--seed',type=int,default=86000)
    args=parser.parse_args()
    try:
        main(args)
    except BaseException as error:
        path=Path(args.output)/'status.json'
        if path.exists():
            state=json.loads(path.read_text())
            if state.get('pid')==os.getpid():
                state.update(status='failed',error=repr(error));path.write_text(json.dumps(state,indent=2))
        raise
