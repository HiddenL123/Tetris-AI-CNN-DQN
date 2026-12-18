"""Read-only paired TSD test. Shift certified starts with legal garbage packets."""
import argparse
import copy
import random
from pathlib import Path

import torch
from curriculum.legacy import run_curriculum_v5 as v
from curriculum.run_curriculum_v6 import Bank, atomic_json, digest
from tetris_ai import native_search
from tetris_ai.model import load_multiplayer_weights


def lifted(root, rows, seed, packet_size=1):
    env = copy.deepcopy(root)
    board = env.player
    if board.pending or board.last_attack or env.pieces:
        raise ValueError('Expected a fresh synthetic demonstration')
    clock = board.clock
    rng = random.Random(seed)
    for offset in range(0, rows, packet_size):
        count = min(packet_size, rows-offset)
        board.enqueue(count)
        board.clock += board.rules.delay
        board.resolve_garbage(rng)
        if board.last_received != count or board.pending:
            raise ValueError('Garbage packet was not inserted in full')
        if board.game_over or any(map(any,board.board[:board.hidden_rows])):
            return None
    board.clock = clock
    board.received = board.last_received = 0
    env._context()
    return env


def certified(root, path, shift):
    """Replay the translated actions using fresh legal movement sequences."""
    env = copy.deepcopy(root)
    for index,action in enumerate(path):
        (x,y),*rest = action
        shifted = ((x,y-shift),*rest)
        if env.outcome:return None
        options = env.get_next_states()
        if shifted not in options:return None
        if index==len(path)-1:
            pre = copy.deepcopy(env)
        v.advance(env,(shifted,options[shifted]))
    return pre if v.hit(env) else None


def choose(env,model):
    entries = v.items(env)
    q = v.scores(model,entries,next(model.parameters()).device)
    return entries,entries[max(range(len(q)),key=q.__getitem__)]


def probe(root,pre,depth,model):
    env = copy.deepcopy(root)
    missed = False
    for _ in range(depth):
        if env.outcome:break
        entries,taken = choose(env,model)
        for action,(state,seq) in entries:
            if action==taken[0] or int(state[1][8])!=2 or int(state[2][3])!=1:continue
            if v.hit(v.advance(copy.deepcopy(env),(action,(state,seq)))):
                missed=True
                break
        v.advance(env,taken)
        if v.hit(env):break
    success = v.hit(env)
    final = copy.deepcopy(pre)
    v.advance(final,choose(final,model)[1])
    return dict(success=int(success),failed_with_legal_tsd=int(not success and missed),
                finish_from_demonstration=int(v.hit(final)))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('datasets/backward-independent-20261214'))
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--count',type=int,default=80)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=73161)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Choose a new output file')
    torch.set_num_threads(1)
    native_search.set_backend('native')
    bank=Bank(args.bank,2)
    models={str(path):load_multiplayer_weights(path,args.device).eval() for path in args.models}
    results=dict(seed=args.seed,device=args.device,bank=bank.signature(),weights={str(p):digest(p) for p in args.models},
                 excluded=[],pairs=[])
    for ref in random.Random(args.seed).sample(bank.refs['train'],args.count):
        row=bank.get(ref)
        cases={}
        for shift in (0,4,8):
            start=lifted(row['env'],shift,args.seed+int(row['external_id'][:12],16))
            if start is None:break
            pre=certified(start,row['paths'][0],shift)
            if pre is None:break
            cases[shift]=(start,pre)
        if len(cases)!=3:
            results['excluded'].append(ref[0])
            continue
        results['pairs'].append(dict(id=ref[0],scores={
            key:{str(s):probe(root,pre,row['depth'],model) for s,(root,pre) in cases.items()}
            for key,model in models.items()}))
    results['sample_size'] = len(results['pairs'])
    metrics = ('success', 'failed_with_legal_tsd', 'finish_from_demonstration')
    results['totals'] = {
        model: {
            shift: {
                metric: sum(row['scores'][model][shift][metric] for row in results['pairs'])
                for metric in metrics
            }
            for shift in ('0', '4', '8')
        }
        for model in models
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,results)
    print(len(results['pairs']),results['totals'])


if __name__=='__main__':main()
