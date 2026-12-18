"""Engine-certified spatial perturbation audit and standalone ContextSpatial distillation."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import json
import random
from pathlib import Path


def shifted(board, dx):
    """Translate without clipping occupied cells."""
    out=[]
    for row in board:
        r=[0]*len(row)
        for x,v in enumerate(row):
            if v:
                if not 0<=x+dx<len(row): return None
                r[x+dx]=v
        out.append(r)
    return out


def remap(action,dx):
    pos,*tail=action
    return ((pos[0]+dx,pos[1]),*tail)


def certified(root,paths,teacher,device):
    import curriculum.legacy.run_curriculum_v5 as v
    valid=[]; refs={}
    for path in paths:
        env=copy.deepcopy(root)
        for i,k in enumerate(path):
            es=dict(v.items(env))
            if env.outcome or k not in es: break
            v.advance(env,(k,es[k]))
            if v.hit(env):
                if i==len(path)-1:
                    d=len(path)
                    if d not in refs: refs[d]=v.greedy(root,teacher,device,d)
                    _,ref,_=refs[d]
                    if v.safe(env,ref,root): valid.append(path)
                break
    if not valid: return None
    d=min(map(len,valid)); valid=[p for p in valid if len(p)==d]
    return dict(env=root,paths=valid,depth=d,reference=refs[d][1],nodes=v.replay_nodes(root,valid))


def mirror_root_and_paths(row):
    """Mirror board and known piece stream; match legal mirrored lock footprints.

    Opponent and garbage RNG are unchanged, so this is a recertified perturbation,
    not an exact symmetry of the entire multiplayer simulator.
    """
    import curriculum.legacy.run_curriculum_v5 as v
    from tetris_ai.tetris import TETROMINOS
    swap={2:3,3:2,4:5,5:4}
    def flip(i): return swap.get(i,i)
    original=row['env']; root=copy.deepcopy(original); b=root.player
    b.board=[list(reversed(r)) for r in b.board]
    b.current_piece=flip(b.current_piece); b.held_piece=flip(b.held_piece)
    b.queue=[flip(i) for i in b.queue]; b.bag=[flip(i) for i in b.bag]
    if not b.is_valid_position(b._get_rotated_piece(b.current_rotation),b.current_pos): return root,[]
    def footprint(entry):
        k, (state,_) = entry
        x,y=k[0]; piece=int(state[2][3]); rot=k[1]
        return {(x+int(i),y+int(j)) for i,j in TETROMINOS[piece][rot]}
    def walk(src,dst,path,prefix):
        if not path: return [prefix]
        if src.outcome or dst.outcome: return []
        es=dict(v.items(src)); k=path[0]
        if k not in es: return []
        entry=(k,es[k]); target={(9-x,y) for x,y in footprint(entry)}
        next_src=v.advance(copy.deepcopy(src),entry); result=[]
        for e in v.items(dst):
            if e[0][2]!=k[2] or footprint(e)!=target: continue
            next_dst=v.advance(copy.deepcopy(dst),e)
            result.extend(walk(next_src,next_dst,path[1:],prefix+[e[0]]))
        return result
    paths=[]
    for path in row['paths']: paths.extend(walk(original,root,path,[]))
    return root,[list(p) for p in dict.fromkeys(tuple(p) for p in paths)]


def variants(row,rng,limit,mirror=True):
    """Small surface edits outside known placement columns; no claim of exact symmetry."""
    env=row['env']; b=env.player.board
    xs={k[0][0]+i for p in row['paths'] for k in p for i in range(-1,5)}
    edits=[]
    for x in range(10):
        if x in xs: continue
        y=next((i for i,r in enumerate(b) if r[x]),len(b))
        if y>env.player.hidden_rows+2: edits.append((x,y-1,1))
        if y<len(b)-1 and y>=env.player.hidden_rows: edits.append((x,y,0))
    rng.shuffle(edits)
    for x,y,value in edits[:limit]:
        root=copy.deepcopy(env); root.player.board[y][x]=value
        yield 'remote_edit',root,row['paths']
    if mirror:
        root,paths=mirror_root_and_paths(row)
        yield 'mirror',root,paths
    for dx in (-2,-1,1,2):
        grid=shifted(b,dx)
        if grid is not None:
            root=copy.deepcopy(env); root.player.board=grid
            yield 'shift',root,[[remap(k,dx) for k in p] for p in row['paths']]


def audit(a,bank,teacher):
    import curriculum.legacy.run_curriculum_v5 as v
    from curriculum.legacy.run_curriculum_v4 import fingerprint
    from tetris_ai.model import load_multiplayer_weights
    rng=random.Random(a.seed); groups={}; rejected={}; seen=set()
    original={fingerprint(r['nodes'][0]) for s in ('train','test') for r in bank[s]}
    for split in ('train','test'):
        for i,row in enumerate(bank[split]):
            groups.setdefault(split+'_original',[]).append((i,row,row))
            for name,root,paths in variants(row,rng,a.edits,not a.no_mirror):
                key=split+'_'+name
                found=certified(root,paths,teacher,a.device)
                if found is None:
                    rejected[key]=rejected.get(key,0)+1; continue
                fp=fingerprint(found['nodes'][0])
                if fp in seen or fp in original: continue
                seen.add(fp); groups.setdefault(key,[]).append((i,row,found))
    result={'rejected':rejected,'groups':{k:len(vs) for k,vs in groups.items()},'models':{}}
    print('CERTIFIED',json.dumps(result['groups']), 'REJECTED',rejected,flush=True)
    for path in a.models:
        m=load_multiplayer_weights(path,a.device)
        if (m.observation_version,m.recovery_weight)!=(teacher.observation_version,teacher.recovery_weight): raise ValueError('Observation mismatch')
        report={}
        for name,entries in groups.items():
            rows=[r for _,_,r in entries]; report[name]=v.natural_score(m,rows,a.device)
            if not name.endswith('_original'):
                # Paired on accepted source puzzles, not all original puzzles.
                report[name]['paired_original']=v.natural_score(m,[r for _,r,_ in entries],a.device)
                report[name]['unique_sources']=len({i for i,_,_ in entries})
        result['models'][str(path)]=report
        print('RESULT',str(path),json.dumps(report),flush=True)
        (a.output/'audit.json').write_text(json.dumps(result,indent=2))


def distill(a,bank,teacher):
    import torch
    import torch.nn.functional as F
    import curriculum.legacy.run_curriculum_v5 as v
    from curriculum.legacy.run_curriculum_v4 import tensors,ranking_loss
    from tetris_ai.model import build_model
    from tetris_ai.multiplayer import BattleMatch
    from rl.run_train import save_weights
    rng=random.Random(a.seed)
    student=build_model(teacher.observation_version,'context_spatial_v2').to(a.device)
    student.recovery_weight=teacher.recovery_weight
    # Independent ordinary games; no held-out tactical roots used for fitting.
    def gather(seed,n):
        rr=random.Random(seed); data=[]; games=0
        while len(data)<n:
            games+=1
            if games>n*2: raise RuntimeError("Too few ordinary states collected")
            e=BattleMatch('balanced','balanced',rr.getrandbits(63),300,player_pps=1.,recovery_weight=teacher.recovery_weight,observation_version=teacher.observation_version)
            while not e.outcome and len(data)<n:
                es=v.items(e)
                if not es: break
                states=[val[0] for _,val in es]; q=teacher.batch_predict(states,a.device)
                if e.pieces%5==0: data.append((states,q))
                v.advance(e,es[max(range(len(es)),key=q.__getitem__)])
            if games%10==0 or len(data)==n: print("DISTILL_COLLECT",seed,len(data),n,flush=True)
        return data
    train=gather(a.seed+100000,a.positions); test=gather(a.seed+200000,a.validation)
    opt=torch.optim.Adam(student.parameters(),lr=a.rate)
    history=[]
    def report(step):
        student.eval(); errors=[]; matches=[]
        with torch.no_grad():
            for states,q in test:
                y=torch.tensor(q,device=a.device); p=student(*tensors(states,a.device)).flatten()
                errors.append(float(F.mse_loss(p,y))); matches.append(int(p.argmax()==y.argmax()))
        rec=dict(step=step,mse=sum(errors)/len(errors),agreement=sum(matches)/len(matches))
        history.append(rec); print('DISTILL',json.dumps(rec),flush=True)
        (a.output/'history.json').write_text(json.dumps(history,indent=2)); save_weights(a.output/f'model_update{step}.pth',student)
        student.train()
    report(0)
    for step in range(1,a.updates+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.batch):
            states,q=rng.choice(train); y=torch.tensor(q,device=a.device); p=student(*tensors(states,a.device)).flatten()
            loss=F.smooth_l1_loss(p,y)+F.smooth_l1_loss(p-p.mean(),y-y.mean())+.1*ranking_loss(p,[int(y.argmax())],.03)
            (loss/a.batch).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),1.); opt.step()
        if step%a.report_every==0 or step==a.updates: report(step)
    save_weights(a.output/'model_final.pth',student)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['audit','distill'])
    p.add_argument('--bank',type=Path,default=Path('logs/curriculum-v5-probe500/natural_bank.pt'))
    p.add_argument('--teacher',type=Path,default=Path('best_models/curriculum_v3_10000/model.pth'))
    p.add_argument('--models',nargs='+',type=Path); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--backend',default='native'); p.add_argument('--seed',type=int,default=75200)
    for k,v in [('edits',4),('positions',2000),('validation',200),('updates',2000),('batch',4),('report-every',250)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--no-mirror',action='store_true')
    p.add_argument('--rate',type=float,default=1e-4); a=p.parse_args()
    if a.mode=='audit' and not a.models: p.error('audit requires --models')
    if min(a.positions,a.validation,a.updates,a.batch,a.report_every)<=0 or a.edits<0: p.error('Invalid counts')
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    torch.manual_seed(a.seed); native_search.set_backend(a.backend)
    teacher=load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    bank=torch.load(a.bank,map_location='cpu',weights_only=False) if a.mode=='audit' else None
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    (audit if a.mode=='audit' else distill)(a,bank,teacher)

if __name__=='__main__': main()
