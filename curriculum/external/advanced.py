"""Build a separate V6 training bank of elevated TSDs, donations and TSTs."""
import argparse
import copy
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

import torch
from curriculum import run_curriculum_v6 as bank
from curriculum.external.run_external_curriculum import make_root, PIECES
from curriculum.legacy import run_curriculum_v5 as engine
from evaluation.diagnostics.tsd_height import lifted
from tetris_ai.collection_io import writer_lock
from tetris_ai.model import load_multiplayer_weights


def triple(teacher, rng, seed):
    """Remove the L overhang and optionally an O from a right-facing TST."""
    x = rng.randint(2, 7)
    board = [[int(i != x and not (i == x+1 and y == 1)) for i in range(10)]
             for y in range(3)]
    path = [((x-2, 16), 180, False, 'rotate'), ((x-1, 19), 90, False, 'rotate')]
    stream = 'LT'
    if rng.random() < .75:
        left = rng.choice([i for i in range(9) if i+1 < x-1 or i > x+1])
        for row in board[:2]:
            row[left:left+2] = [0, 0]
        stream = 'O' + stream
        path.insert(0, ((left-1, 19), 0, False, 'other'))
    board.insert(0, [int(i==x-1) for i in range(10)])
    return make_root(dict(board=board,stream=stream),teacher,seed), path, stream


def transform(env, path, stream, rows, packet, hold, seed):
    root = lifted(env, rows, seed, packet)
    if root is None:
        return None
    board = root.player
    if hold:
        if board.held_piece != -1 or board.hold_used or any(k[2] for k in path):
            raise ValueError('Expected no-hold demonstration')
        spare = random.Random(seed).choice([p for p in PIECES if p not in stream])
        board.bag.insert(0, board.queue.pop())
        board.queue.insert(0,board.current_piece)
        board.current_piece = PIECES.index(spare)
        stream = spare + stream
    if not board.is_valid_position(board._get_rotated_piece(0),board.current_pos):
        return None
    root._context()
    keys = [((x,y-rows),rot,used or (hold and i==0),last)
            for i,((x,y),rot,used,last) in enumerate(path)]
    return root, keys, stream


def certify(root, keys, goal, teacher, device):
    """Replay legal locks, enforcing the external demonstration safety checks."""
    env = copy.deepcopy(root)
    holes,_ = engine.health(root.player)
    path = []
    for i,key in enumerate(keys):
        if env.outcome:
            return None
        options = env.get_next_states()
        if key not in options:
            # Lock histories may differ for preparation pieces after using hold.
            if i == len(keys)-1:
                return None
            key = next((k for k in options if k[:3]==key[:3]),None)
            if key is None:
                return None
        path.append(key)
        engine.advance(env,(key,options[key]))
        if i+1 < len(keys):
            h,z = engine.health(env.player)
            if z>=19 or h>holes+4 or engine.hit(env,goal):
                return None
    if not engine.hit(env,goal):
        return None
    solved,reference,_ = engine.greedy(root,teacher,device,len(keys),goal_lines=goal)
    if solved or not engine.safe(env,reference,root):
        return None
    nodes = engine.replay_nodes(root,[path],goal_lines=goal)
    return dict(env=root,reference=reference,nodes=nodes,depth=len(keys),paths=[path],
                key=bank.geometry_key(root),goal_lines=goal)


def geometry(env):
    grid = env.player.board[env.player.hidden_rows:]
    return min(bytes(bool(x) for r in grid for x in r),
               bytes(bool(x) for r in grid for x in reversed(r)))


def protected_variants(report, source, teacher):
    """Reconstruct the evaluated boards, verifying the saved root identities."""
    parents = {m['external_id']:(m['file'],0,False) for m in source.meta
               if m['split']=='train' and 'external_id' in m}
    boards = set()
    for case in report['cases']:
        seed = case['seed']
        rng = random.Random(seed)
        if case['family']=='triple':
            env,path,stream = triple(teacher,rng,seed)
        else:
            src = source.get(parents[case['parent']])
            env,path,stream = src['env'],src['paths'][0],src['external_known_stream']
        root,_,_ = transform(env,path,stream,case['rows'],rng.choice([1,2,4]),case['hold'],seed)
        if bank.geometry_key(root)!=case['key']:
            raise ValueError('Evaluation variant changed')
        boards.add(geometry(root))
    return boards


@torch.no_grad()
def build(a):
    bank.seed_all(a)
    source = bank.Bank(a.source,4)
    holdout = bank.Bank(a.independent,1)
    cfg = bank.read_json(a.source/'collection_config.json')
    weights = Path(cfg['teacher']['path'])
    if bank.digest(weights) != cfg['teacher']['sha256']:
        raise ValueError('Teacher changed')
    teacher = load_multiplayer_weights(weights,a.device).eval().requires_grad_(False)
    if [teacher.observation_version,teacher.recovery_weight] != cfg['semantics']:
        raise ValueError('Teacher semantics mismatch')
    sources = {'donation':[], 'raised':[]}
    for m in source.meta:
        if m['split']!='train':
            continue
        if m.get('external_source')=='fumen_synthetic_queue' and m['external_family'].startswith('donation'):
            sources['donation'].append((m['file'],0,False))
        elif m.get('external_source')=='practice_backward_demonstration':
            sources['raised'].append((m['file'],0,False))
    random.Random(a.seed).shuffle(sources['raised'])
    counts = dict(original=a.original,raised=a.raised,donation=a.donations,triple=a.triples)
    settings = dict(version=1,source=source.signature(),independent=holdout.signature(),
                    counts=counts,seed=a.seed,device=a.device,backend=a.backend)
    if a.openers:
        from curriculum.external.openings import overhang, queue_split, reflected
        queues,train_queues,test_queues = queue_split(a.seed)
        if a.openers>len(train_queues):
            raise ValueError('Too many opening queues requested')
        counts['opening'] = a.openers
        settings.update(version=2,shape_probe=bank.digest(a.protect_shapes),
                        held_out_queues=test_queues)
    if a.protect_transfer:
        settings['protected_transfer'] = bank.digest(a.protect_transfer)
    dest = a.output
    if not dest.exists():
        dest.mkdir(parents=True)
        bank.atomic_json(dest/'advanced.json',settings)
    if bank.read_json(dest/'advanced.json')!=settings:
        raise ValueError('Cannot resume a different bank')
    (dest/'train').mkdir(exist_ok=True)
    shutil.copy2(a.source/'collection_config.json',dest/'collection_config.json')
    protected = set()
    if a.openers:
        from evaluation.diagnostics.triple_shapes import shape_root
        probe = bank.read_json(a.protect_shapes)
        for pair in probe['pairs']:
            for label in pair['scores']:
                protected.add(geometry(shape_root(teacher,pair['x'],label[0],int(label[1:]),pair['seed'])))
    if a.protect_transfer:
        protected.update(protected_variants(bank.read_json(a.protect_transfer),source,teacher))
    print('Checking protected splits',flush=True)
    for data,splits in [(source,('validation','test')),(holdout,('train',))]:
        for split in splits:
            for ref in data.refs[split]+data.controls[split]:
                env = data.get(ref)['env']
                protected.add(geometry(env))
                if data is holdout and a.protect_transfer:
                    for rows in (4,8):
                        variant = lifted(env,rows,73161+int(data.get(ref)['external_id'][:12],16))
                        if variant is not None:
                            protected.add(geometry(variant))
    # The original validation split is read only. No test data is copied.
    for m in source.meta:
        if m['split']=='validation':
            p = a.source/m['file']
            q = dest/m['file']
            q.parent.mkdir(exist_ok=True)
            if not q.exists() or bank.digest(q)!=m['sha256']:
                shutil.copy2(p,q)
            bank.atomic_json(q.with_suffix('.json'),m)
    existing = [m for m in bank.manifests(dest) if m['split']=='train']
    seen = {k for m in existing for k in m['keys']}
    done = Counter(m['category'] for m in existing)
    print('Resume',dict(done),'targets',counts,flush=True)
    for category,target in counts.items():
        attempt = max((m['attempt'] for m in existing if m['category']==category),default=-1)+1
        while done[category]<target:
            if attempt >= max(200,target*15):
                raise RuntimeError(f'Insufficient certified {category} examples: {done}')
            seed = a.seed + list(counts).index(category)*1000000 + attempt
            rng = random.Random(seed)
            attempt += 1
            goal = 3 if category=='triple' else 2
            mirrored = False
            if category=='opening':
                if attempt>len(train_queues):
                    raise RuntimeError('No more distinct training queues')
                stream = train_queues[attempt-1]
                env = make_root(dict(board=[[0]*10],stream=stream),teacher,seed)
                path = rng.choice(queues[stream])
                family,parent = 'first_bag_TSD',None
            elif goal==3 and a.openers:
                shape = 'LSI'[done[category]%3]
                env,path,stream = overhang(teacher,rng,seed,shape)
                family,parent = 'TST_'+shape+'_overhang',None
            elif goal==3:
                env,path,stream = triple(teacher,rng,seed)
                family = 'TST_L_overhang'
                parent = None
            else:
                pool = sources['donation' if category=='donation' else 'raised']
                offset = a.original if category=='raised' else 0
                src = source.get(pool[(offset+attempt-1)%len(pool)])
                env,path,stream = src['env'],src['paths'][0],src['external_known_stream']
                family,parent = src['external_family'],src['external_id']
                if geometry(env) in protected:
                    continue
            if category=='original':
                row = dict(src,goal_lines=2)
                shift,packet,hold = 0,1,False
            else:
                shift = (2,4,6,8,10)[done[category]%5]
                if category=='donation':
                    shift = (2,4,6,8)[done[category]%4]
                if goal==3 and done[category]%6==5:
                    shift = 0
                packet = rng.choice([1,2,4])
                hold = rng.random()<.4
                if a.openers and category!='opening':
                    shift = done[category]%11 if goal==3 else 1+done[category]%10
                    mirrored = rng.random()<(.2 if goal==3 else .5)
                    if mirrored:
                        env,path,stream = reflected(env,path,stream,teacher,seed)
                if category=='opening':
                    shift,packet,hold = 0,1,path[0][2]
                    example = (env,path,stream)
                else:
                    example = transform(env,path,stream,shift,packet,hold,seed)
                if example is None:
                    continue
                root,keys,stream = example
                if (category!='opening' and geometry(root) in protected) or bank.geometry_key(root) in seen:
                    continue
                row = certify(root,keys,goal,teacher,a.device)
                if row is None:
                    continue
                uid = hashlib.sha256(f'{category}:{seed}:{parent}'.encode()).hexdigest()
                row.update(external_source='synthetic_'+category,external_id=uid,
                           external_known_stream=stream,external_hold=None,
                           external_family=family,external_synthetic_context=True)
            if row['key'] in seen:
                continue
            seen.add(row['key'])
            info = dict(category=category,attempt=attempt-1,seed=seed,goal_lines=goal,
                        garbage=shift,packet=packet,first_hold=hold,parent=parent)
            if a.openers:
                info.update(mirrored=mirrored,stream=stream)
            row['augmentation'] = info
            idx = len(seen)-1
            file = dest/'train'/f'game_{idx:07d}.pt'
            bank.atomic_torch(file,dict(rows=[row],controls=[]))
            bank.atomic_json(file.with_suffix('.json'),dict(**info,split='train',index=idx,
                positive=1,controls=0,keys=[row['key']],probes=1,reasons={'demonstrated':1},
                external_id=row['external_id'],external_family=family,external_source=row['external_source'],
                file=str(file.relative_to(dest)),sha256=bank.digest(file)))
            done[category]+=1
            if done[category]%25==0 or done[category] in (1,target):
                print(category,done[category], 'attempts',attempt,flush=True)
    final = bank.Bank(dest,1)
    bank.atomic_json(dest/'complete.json',dict(counts=dict(done),signature=final.signature()))
    print('CERTIFIED',dict(done),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('datasets/backward-certified-20261213'))
    p.add_argument('--independent',type=Path,default=Path('datasets/backward-independent-20261214'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protect-transfer',type=Path,help='Exclude boards and mirrors in an advanced transfer report')
    p.add_argument('--openers',type=int,default=0,help='Enable all-height L/S/I and mirrored variants plus this many certified empty-board openers')
    p.add_argument('--protect-shapes',type=Path,help='Shape sweep to exclude in opening mode')
    p.add_argument('--seed',type=int,default=171212)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',default='native')
    p.add_argument('--threads',type=int,default=1)
    for name,count in [('original',128),('raised',384),('donations',32),('triples',96)]:
        p.add_argument('--'+name,type=int,default=count)
    a=p.parse_args()
    if a.openers and not (a.protect_transfer and a.protect_shapes):
        p.error('Opening mode requires both evaluation exclusions')
    if min(a.original,a.raised,a.donations,a.triples,a.openers)<0 or a.threads<1:
        p.error('Invalid counts or threads')
    with writer_lock(a.output.with_suffix('.writer.lock')):
        build(a)
