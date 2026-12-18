"""Isolated tactical imitation test and V4 acquisition (requires curriculum/legacy/run_curriculum_v3.py)."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

PROFILES = ('balanced', 'combo', 'pressure')


def execute(board, item):
    action, (_, seq) = item
    b = copy.deepcopy(board)
    b.play_moves(action, mode='realistic', move_seq=seq)
    return b


def terminal_node(board, family):
    from curriculum.legacy.run_curriculum_v3 import hit
    items = list(board.get_next_states().items())
    # The candidate line count is only a prefilter; actual engine spin/clear is decisive.
    lines = 2 if family == 'tsd' else 4
    valid = []
    for i, item in enumerate(items):
        if int(item[1][0][1][8]) != lines:
            continue
        b = execute(board, item)
        if not b.game_over and hit(b, family):
            valid.append(i)
    return dict(states=[v[0] for _, v in items], valid=valid, children={})


def certify(board, family, level):
    """All legal successful choices for an exact one/two-placement board-only puzzle."""
    from curriculum.legacy.run_curriculum_v3 import hit
    if level == 1:
        return terminal_node(board, family)
    items = list(board.get_next_states().items())
    children = {}
    for i, item in enumerate(items):
        b = execute(board, item)
        if b.game_over:
            continue
        # Reject roots with an immediate attack: they are not construction puzzles.
        if hit(b, family):
            return None
        child = terminal_node(b, family)
        if child['valid']:
            children[i] = child
    return dict(states=[v[0] for _, v in items], valid=list(children), children=children)


def fingerprint(node):
    import numpy as np
    h = hashlib.sha256()
    for state in node['states']:
        for part in state:
            a = np.ascontiguousarray(part, dtype=np.float32)
            h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def build_bank(model, counts, seed, excluded):
    from tetris_ai.multiplayer import BattleMatch
    from curriculum.legacy.run_curriculum_v3 import prepared
    rng = random.Random(seed)
    bank = {}
    for skill, count in counts.items():
        family, level = skill.split('_L'); level = int(level)
        rows = []; rejected = duplicates = 0
        for i in range(count):
            profile = PROFILES[i % len(PROFILES)]
            for attempt in range(80):
                env = BattleMatch(profile, 'balanced', rng.getrandbits(64), 1000,
                    player_pps=1., recovery_weight=model.recovery_weight,
                    observation_version=model.observation_version)
                if not prepared(env, rng, family, level):
                    rejected += 1; continue
                root = certify(env.player, family, level)
                if root is None or not root['valid']:
                    rejected += 1; continue
                key = fingerprint(root)
                if key in excluded:
                    duplicates += 1; continue
                excluded.add(key); rows.append(root); break
            else:
                raise RuntimeError(f'Cannot generate distinct certified {skill} puzzle {i}; rejected={rejected}, duplicates={duplicates}')
            if (i+1)%10 == 0:
                print('BANK',skill,i+1,'/',count,flush=True)
        bank[skill] = rows
        print('CERTIFIED',skill,len(rows),'rejected',rejected,'duplicates',duplicates,flush=True)
    return bank


def tensors(states, device):
    import numpy as np
    import torch
    parts = [torch.as_tensor(np.asarray([s[i] for s in states]),dtype=torch.float32,device=device) for i in range(3)]
    if parts[0].ndim == 3:
        parts[0] = parts[0].unsqueeze(1)
    return parts


def ranking_loss(q, valid, margin=.25):
    """Only require the best valid choice to outrank every invalid choice."""
    import torch
    mask = torch.zeros(len(q),dtype=torch.bool,device=q.device)
    mask[valid] = True
    if not mask.any():
        raise ValueError('No valid action')
    if mask.all():
        return q.sum()*0
    return torch.relu(margin + q[~mask].max() - q[mask].max())


def node_metrics(q, valid):
    import numpy as np
    q = np.asarray(q); mask = np.zeros(len(q), dtype=bool); mask[valid] = True
    return int(np.argmax(q) in valid), (float(q[mask].max()-q[~mask].max()) if (~mask).any() else None)


def score_bank(model, bank, device):
    import numpy as np
    import torch
    result = {}
    old = model.training; model.eval()
    try:
        with torch.inference_mode():
            for skill, roots in bank.items():
                wins = first = 0; gaps = []; children = child_wins = 0; child_gaps=[]
                for root in roots:
                    q = model.batch_predict(root['states'], device)
                    ok, gap = node_metrics(q, root['valid']); first += ok
                    if gap is not None: gaps.append(gap)
                    choice = int(np.argmax(q))
                    # Evaluate every certified continuation, not just the chosen one.
                    child_ok = {}
                    for i, child in root['children'].items():
                        cq = model.batch_predict(child['states'],device)
                        good, cg = node_metrics(cq,child['valid'])
                        children += 1; child_wins += good; child_ok[i] = good
                        if cg is not None: child_gaps.append(cg)
                    wins += int(bool(ok) and (not root['children'] or bool(child_ok.get(choice))))
                result[skill] = dict(n=len(roots), success=wins/len(roots), first_action=first/len(roots),
                    mean_gap=float(np.mean(gaps)) if gaps else None, child_n=children,
                    continuation_accuracy=child_wins/children if children else None,
                    continuation_gap=float(np.mean(child_gaps)) if child_gaps else None)
    finally:
        model.train(old)
    return result


def select_node(root, rng):
    # Equal root/continuation sampling keeps the setup move from being drowned out.
    if root['children'] and rng.random() < .5:
        return rng.choice(list(root['children'].values()))
    return root


def update(model, optimizer, nodes, device, margin):
    import torch
    optimizer.zero_grad(set_to_none=True)
    loss_total=0.
    for node in nodes:
        q=model(*tensors(node['states'],device)).flatten()
        loss=ranking_loss(q,node['valid'],margin)/len(nodes)
        loss.backward(); loss_total+=loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return loss_total


def run(a):
    import numpy as np
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    from rl.run_train import save_weights
    from curriculum.legacy.run_curriculum_v3 import write, tactical_tests, read_panel, evaluate
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads); native_search.set_backend(a.backend)
    if a.output.exists(): raise FileExistsError(a.output)
    model=load_multiplayer_weights(a.weights,a.device)
    if not hasattr(model,'optimizer') or model.observation_version not in (4,5):
        raise ValueError('Expected a v4/v5 DQN model checkpoint')
    a.output.mkdir(parents=True)
    write(a.output/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    counts={'tsd_L1':a.train_examples,'tsd_L2':a.train_examples}
    if a.command=='acquire':
        counts.update(tetris_L1=max(3,a.train_examples//3),tetris_L2=max(3,a.train_examples//3))
    seen=set()
    train=build_bank(model,counts,a.seed+100,seen)
    val=build_bank(model,{k:a.test_examples for k in counts},a.seed+200,seen)
    # The test set is never used for gradients. It is monitored; use a fresh audit for final claims.
    opt=torch.optim.Adam(model.parameters(),lr=a.rate)
    rng=random.Random(a.seed+300)
    panel=read_panel(a.benchmark) if a.eval_seeds else None
    history=[]; best=None; retained_best=None; window=[]
    write(a.output/'bank_manifest.json', {split:{k:[fingerprint(n) for n in roots] for k,roots in bank.items()} for split,bank in (('train',train),('heldout',val))})
    def report(step):
        nonlocal best, retained_best
        tr=score_bank(model,train,a.device); va=score_bank(model,val,a.device)
        rec=dict(step=step,train=tr,heldout=va,loss=sum(window)/len(window) if window else None)
        window.clear()
        if a.live_examples:
            scores,details=tactical_tests(model,a.device,PROFILES,a.seed+400,a.live_examples)
            rec['live_tactical']=scores
        if panel:
            metrics,games=evaluate(model,*panel,a.device,a.eval_seed,a.eval_seeds)
            rec['benchmark']=metrics
            write(a.output/f'games_{step}.json',games)
        history.append(rec); write(a.output/'history.json',history)
        print('RESULT',json.dumps(rec),flush=True)
        save_weights(a.output/f'model_update{step}.pth',model)
        # Acquisition selection: prioritize held-out construction, execution, then Tetris retention.
        key=(va['tsd_L2']['success'],va['tsd_L1']['success'],
             sum(va[k]['success'] for k in va if k.startswith('tetris')))
        if best is None or key>best:
            best=key;save_weights(a.output/'model_best.pth',model)
            write(a.output/'selected.json',dict(step=step,key=key,heldout=va))
        # Separate retention-filtered checkpoint; no Elo gate during acquisition.
        base=history[0]['heldout']
        retains=all(va[k]['success'] >= base[k]['success']-.1000001 for k in va if k.startswith('tetris') or k=='tsd_L1')
        if retains and (retained_best is None or key>retained_best):
            retained_best=key;save_weights(a.output/'model_retained.pth',model)
            write(a.output/'selected_retained.json',dict(step=step,key=key,heldout=va))
    report(0)
    model.train()
    for step in range(1,a.updates+1):
        nodes=[]
        for _ in range(a.batch):
            if a.command=='acquire':
                skill=rng.choices(('tsd_L1','tsd_L2','tetris_L1','tetris_L2'),(.35,.45,.05,.15))[0]
            else:
                skill=rng.choice(('tsd_L1','tsd_L2'))
            nodes.append(select_node(rng.choice(train[skill]),rng))
        window.append(update(model,opt,nodes,a.device,a.margin))
        if step%a.report_every==0 or step==a.updates:
            report(step)
    save_weights(a.output/'model_final.pth',model)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('probe','acquire'):
        q=sub.add_parser(name)
        q.add_argument('--weights',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
        q.add_argument('--train-examples',type=int,default=50 if name=='probe' else 120,help='Per TSD level')
        q.add_argument('--test-examples',type=int,default=30,help='Per skill')
        q.add_argument('--updates',type=int,default=1000 if name=='probe' else 4000)
        q.add_argument('--report-every',type=int,default=250 if name=='probe' else 1000)
        q.add_argument('--batch',type=int,default=4);q.add_argument('--rate',type=float,default=1e-5 if name=='probe' else 3e-6)
        q.add_argument('--margin',type=float,default=.25);q.add_argument('--seed',type=int,default=64201)
        q.add_argument('--device',choices=('cpu','cuda'),default='cuda');q.add_argument('--threads',type=int,default=4)
        q.add_argument('--backend',choices=('native','python','auto'),default='native')
        q.add_argument('--live-examples',type=int,default=0 if name=='probe' else 10)
        q.add_argument('--benchmark',type=Path,default=Path('benchmarks/v1'));q.add_argument('--eval-seeds',type=int,default=0)
        q.add_argument('--eval-seed',type=int,default=151000)
    a=p.parse_args()
    if min(a.train_examples,a.test_examples,a.updates,a.report_every,a.batch,a.threads)<=0 or min(a.live_examples,a.eval_seeds)<0 or not 0<a.rate<1 or not 0<a.margin<100:
        p.error('Invalid counts, rate or margin')
    run(a)

if __name__=='__main__': main()
