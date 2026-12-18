"""Natural-board TSD acquisition. Requires V3 and V4 scripts in repository root."""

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


def health(board):
    rows = board.board[board.hidden_rows:]
    heights = [next((len(rows)-i for i,r in enumerate(rows) if r[x]),0) for x in range(10)]
    holes = sum(not rows[i][x] for x,h in enumerate(heights) for i in range(len(rows)-h,len(rows)))
    return int(holes), max(heights)


def items(env):
    return list(env.get_next_states().items())


def scores(model, entries, device):
    return model.batch_predict([v[0] for _,v in entries],device)


def advance(env, entry):
    action,(_,seq)=entry
    env.step(action,seq,mode='realistic')
    return env


def hit(env, goal_lines=2):
    return env.player.last_lines==goal_lines and env.player.last_spin=='T Full' and not env.player.game_over


def greedy(env, model, device, depth, stop_on_hit=True, *, goal_lines=2):
    """Full live rollout with deterministic cloned opponent and garbage RNG."""
    env=copy.deepcopy(env); trace=[]; found=False
    for _ in range(depth):
        if env.outcome: break
        es=items(env)
        if not es: break
        q=scores(model,es,device); i=max(range(len(es)),key=q.__getitem__)
        trace.append(es[i][0]); advance(env,es[i])
        if hit(env,goal_lines):
            found=True
            if stop_on_hit: return True,env,trace
    return found,env,trace


def safe(candidate, reference, start, hole_slack=1, height_slack=2):
    """Conservative endpoint filter, not a proof of optimality."""
    if candidate.player.game_over or candidate.outcome in ('loss','draw'): return False
    h,z=health(candidate.player); rh,rz=health(reference.player); sh,sz=health(start.player)
    return h<=rh+hole_slack and z<=rz+height_slack and h<=sh+2 and z<=max(sz+3,10)


def slot_score(state):
    """Search-only geometric hint: near-complete T-shaped cavities. No training label."""
    import numpy as np
    b=np.asarray(state[0]).reshape(-1,10)!=0
    mask=(~(b[1:-1,:-2]|b[1:-1,1:-1]|b[1:-1,2:]|b[2:,1:-1])) & b[2:,:-2] & b[2:,2:]
    values=(b[1:-1].sum(1)+b[2:].sum(1))[:,None]+.5*(b[:-2,:-2]|b[:-2,2:])
    return float(values[mask].max()) if mask.any() else 0.


def branches(es,q,width,rng):
    """Mix teacher preference, geometry and exploration; no exhaustive claim."""
    n=len(es); chosen=[]
    def add(order,limit):
        added=0
        for i in order:
            if i not in chosen:
                chosen.append(i); added+=1
                if added>=limit or len(chosen)>=width: break
    # All 2-line candidates are separately checked by the search, not capped here.
    add(sorted(range(n),key=lambda i:q[i],reverse=True),max(1,width//3))
    if len(chosen)<width:
        add(sorted(range(n),key=lambda i:slot_score(es[i][1][0])-.15*es[i][1][0][1][9],reverse=True),max(1,width//2))
    rest=list(range(n)); rng.shuffle(rest)
    if len(chosen)<width: add(rest,width-len(chosen))
    return chosen[:width]


def search(root,teacher,device,depth,beam,width,rng):
    """Bounded live beam. Return certified safe construction paths, not all solutions."""
    refs={}; frontier=[(copy.deepcopy(root),[],0.)]; solutions=[]
    for d in range(1,depth+1):
        nxt=[]
        for env,path,_ in frontier:
            if env.outcome: continue
            es=items(env)
            if not es: continue
            q=scores(teacher,es,device)
            ix=branches(es,q,width,rng)
            ix=list(dict.fromkeys([i for i,e in enumerate(es) if int(e[1][0][1][8])==2]+ix))
            for i in ix:
                child=advance(copy.deepcopy(env),es[i]); new=path+[es[i][0]]
                if hit(child):
                    if d==1: return [],'immediate'
                    if d not in refs: refs[d]=greedy(root,teacher,device,d)
                    already,ref,_=refs[d]
                    if not already and safe(child,ref,root): solutions.append(new)
                    continue
                if child.outcome: continue
                # Avoid dangerous intermediate stacks; diversify with geometric hint.
                h,z=health(child.player); sh,sz=health(root.player)
                if z>=19 or h>sh+4: continue
                merit=q[i]+.06*slot_score(es[i][1][0])-.025*h-.01*z
                nxt.append((child,new,merit))
        if solutions: return solutions,'found'
        nxt.sort(key=lambda v:v[2],reverse=True)
        # Keep different first moves represented where possible; avoid merging distinct RNG/hold futures.
        unique=[]; used=set()
        for row in nxt:
            first=row[1][0]
            if first not in used:
                used.add(first); unique.append(row)
            if len(unique)>=beam: break
        if len(unique)<beam:
            ids={id(row) for row in unique}
            unique.extend(row for row in nxt if id(row) not in ids and len(unique)<beam)
        frontier=unique
        if not frontier: break
    return [],'not_found'


def replay_nodes(root,paths,*,goal_lines=2):
    """Group all discovered next actions at shared prefixes; retain unknown alternatives."""
    nodes=[]
    def visit(env,seqs):
        es=items(env); by={e[0]:i for i,e in enumerate(es)}; groups={}
        for seq in seqs:
            if seq: groups.setdefault(seq[0],[]).append(seq[1:])
        if not groups: return
        if not all(k in by for k in groups): raise RuntimeError('Certified path failed deterministic replay')
        nodes.append(dict(states=[v[0] for _,v in es],valid=[by[k] for k in groups]))
        for k,tails in groups.items():
            child=advance(copy.deepcopy(env),es[by[k]])
            if any(not t for t in tails) and not hit(child,goal_lines): raise RuntimeError('Certified spin failed replay')
            if any(t for t in tails): visit(child,tails)
    visit(copy.deepcopy(root),paths)
    return nodes


def collect(source,teacher,a,seed,target,control_target):
    from tetris_ai.multiplayer import BattleMatch
    from curriculum.legacy.run_curriculum_v4 import PROFILES, fingerprint
    rng=random.Random(seed); positive=[]; controls=[]; seen=set(); probes=0; games=0; counts={}
    while probes<a.max_probes and games<a.max_probes and (len(positive)<target or len(controls)<control_target):
        env=BattleMatch(PROFILES[games%3],'balanced',rng.getrandbits(64),a.game_cap,
                        player_pps=1.,recovery_weight=source.recovery_weight,observation_version=source.observation_version)
        games+=1
        while not env.outcome and probes<a.max_probes and (len(positive)<target or len(controls)<control_target):
            es=items(env)
            if not es: break
            q=scores(source,es,a.device)
            # Sample actual states, including ordinary pressure. No synthetic board injection.
            if env.pieces>=8 and env.pieces%a.stride==0 and env.pieces+a.depth<a.game_cap:
                states=[v[0] for _,v in es]; key=fingerprint({'states':states})
                if key not in seen:
                    seen.add(key); probes+=1
                    paths=[]; reason='control_only'
                    if len(positive)<target and health(env.player)[1]<18:
                        paths,reason=search(env,teacher,a.device,a.depth,a.beam,a.width,rng)
                    counts[reason]=counts.get(reason,0)+1
                    if paths:
                        nodes=replay_nodes(env,paths)
                        _,ref,_=greedy(env,teacher,a.device,len(paths[0]))
                        positive.append(dict(env=copy.deepcopy(env),reference=ref,nodes=nodes,depth=len(paths[0]),paths=paths,key=key))
                    elif len(controls)<control_target and reason!='immediate':
                        # No found construction is NOT proof no construction exists.
                        tq=scores(teacher,es,a.device)
                        controls.append(dict(states=states,target=tq,pressure=health(env.player)[1],key=key,env=copy.deepcopy(env)))
                    if probes%10==0 or paths:
                        print('COLLECT',seed,'probes',probes,'positive',len(positive),'controls',len(controls),counts,flush=True)
            i=max(range(len(es)),key=q.__getitem__)
            advance(env,es[i])
    print('COLLECTION_DONE',seed,dict(probes=probes,games=games,positive=len(positive),controls=len(controls),counts=counts),flush=True)
    return positive,controls,dict(probes=probes,games=games,counts=counts)


def natural_score(model,rows,device):
    wins=first=safe_wins=0; holes=[]; height=[]
    for r in rows:
        root=r['env']; es=items(root); q=scores(model,es,device)
        first+=int(max(range(len(es)),key=q.__getitem__) in r['nodes'][0]['valid'])
        ok,end,_=greedy(root,model,device,r['depth'],goal_lines=r.get('goal_lines',2)); wins+=ok
        h,z=health(end.player); sh,sz=health(root.player)
        holes.append(h-sh); height.append(z-sz)
        safe_wins+=int(ok and safe(end,r['reference'],root))
    n=len(rows)
    return dict(n=n,success=wins/n,known_first=first/n,safe_success=safe_wins/n,hole_change=sum(holes)/n,height_change=sum(height)/n)


def control_score(model,rows,device):
    import numpy as np
    gaps=[]; agree=0; holes=[]; heights=[]; survived=0
    for r in rows:
        q=np.asarray(model.batch_predict(r['states'],device)); t=np.asarray(r['target'])
        agree+=int(q.argmax()==t.argmax()); gaps.append(float(np.mean(((q-q.mean())-(t-t.mean()))**2)))
        _,end,_=greedy(r['env'],model,device,4,stop_on_hit=False)
        h,z=health(end.player); sh,sz=health(r['env'].player)
        holes.append(h-sh); heights.append(z-sz); survived+=not end.player.game_over
    return dict(n=len(rows),agreement=agree/len(rows),centered_mse=sum(gaps)/len(gaps),hole_change=sum(holes)/len(rows),height_change=sum(heights)/len(rows),survival=survived/len(rows))


def loss_node(model,node,device,margin,control=False):
    import torch
    import torch.nn.functional as F
    from curriculum.legacy.run_curriculum_v4 import tensors,ranking_loss
    q=model(*tensors(node['states'],device)).flatten()
    if not control: return ranking_loss(q,node['valid'],margin)
    t=torch.as_tensor(node['target'],dtype=q.dtype,device=q.device)
    # Match relative teacher values and preserve top-action preference, without inventing negative TSD labels.
    return F.smooth_l1_loss(q-q.mean(),t-t.mean())+.2*ranking_loss(q,[int(t.argmax())],.03)


def ordinary_audit(model,teacher,a):
    """Unmodified full matches, fixed teacher opponent, never used for training."""
    from tetris_ai.multiplayer import BattleMatch
    records=[]
    for j in range(a.audit_games):
        env=BattleMatch(('balanced','combo','pressure')[j%3],'balanced',a.seed+90000+j,1000,
                        player_pps=1.,recovery_weight=model.recovery_weight,observation_version=model.observation_version)
        env.set_opponent_model(teacher)
        tsd=tetris=holes=height=0
        while not env.outcome:
            es=items(env)
            if not es: raise RuntimeError('No candidates in ordinary audit')
            q=scores(model,es,a.device); action,(_,seq)=es[max(range(len(es)),key=q.__getitem__)]
            env.step(action,seq,mode='realistic',opponent_model=teacher)
            tsd+=hit(env); tetris+=env.player.last_lines==4
            h,z=health(env.player); holes+=h; height+=z
        n=max(1,env.pieces)
        records.append(dict(seed=a.seed+90000+j,outcome=env.outcome,pieces=env.pieces,tsd=tsd,tetris=tetris,
                            holes_per_board=holes/n,height_per_board=height/n,sent=env.player.sent,generated=env.player.generated))
    n=sum(r['pieces'] for r in records)
    return dict(games=records,tsd_per_100=100*sum(r['tsd'] for r in records)/max(1,n),
                tetris_per_100=100*sum(r['tetris'] for r in records)/max(1,n),
                mean_holes=sum(r['holes_per_board']*r['pieces'] for r in records)/max(1,n),
                mean_height=sum(r['height_per_board']*r['pieces'] for r in records)/max(1,n))


def run(a):
    import numpy as np
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    from rl.run_train import save_weights
    from curriculum.legacy.run_curriculum_v3 import write,tactical_tests,read_panel,evaluate
    from curriculum.legacy.run_curriculum_v4 import build_bank,score_bank,select_node,PROFILES
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    native_search.set_backend(a.backend)
    if a.output.exists(): raise FileExistsError(a.output)
    model=load_multiplayer_weights(a.weights,a.device); teacher=load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    if model.observation_version!=teacher.observation_version or model.recovery_weight!=teacher.recovery_weight:
        raise ValueError('Teacher and student observation/recovery semantics must match')
    a.output.mkdir(parents=True); write(a.output/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    model.eval()
    train,controls,meta=collect(model,teacher,a,a.seed+100,a.train_n,a.controls)
    test,control_test,meta_test=collect(model,teacher,a,a.seed+200,a.test_n,max(2,a.controls//3))
    # Exact candidate-observation duplicate guard across independent game seeds.
    keys={r['key'] for r in train+controls}; test=[r for r in test if r['key'] not in keys]; control_test=[r for r in control_test if r['key'] not in keys]
    write(a.output/'collection.json',dict(train=meta,test=meta_test,counts=[len(train),len(test),len(controls),len(control_test)]))
    if min(len(train),len(test),len(controls),len(control_test))==0 or len(train)<a.min_train or len(test)<a.min_test:
        raise RuntimeError('Insufficient natural positives/controls; inspect collection.json, increase --max-probes or search depth/width. No training performed.')
    # Keep verified trajectories for reuse. Trusted local torch artifact, not a model checkpoint.
    torch.save(dict(train=train,test=test,controls=controls,control_test=control_test),a.output/'natural_bank.pt')
    seen=set(); counts={k:a.maintenance for k in ('tsd_L1','tsd_L2','tetris_L1','tetris_L2')}
    maintenance=build_bank(model,counts,a.seed+300,seen)
    validation=build_bank(model,{k:a.maintenance_test for k in counts},a.seed+400,seen)
    panel=read_panel(a.benchmark) if a.eval_seeds else None
    opt=torch.optim.Adam(model.parameters(),lr=a.rate); rng=random.Random(a.seed+500); history=[]; best=None; base=None; streak=0; window=[]
    def report(step):
        nonlocal best,base,streak
        model.eval(); tr=natural_score(model,train,a.device); va=natural_score(model,test,a.device)
        syn=score_bank(model,validation,a.device); ct=control_score(model,control_test,a.device)
        rec=dict(step=step,natural_train=tr,natural_heldout=va,maintenance=syn,controls=ct,loss=sum(window)/len(window) if window else None)
        window.clear()
        if a.live_examples: rec['live_tactical']=tactical_tests(model,a.device,PROFILES,a.seed+600,a.live_examples)[0]
        if panel:
            rec['benchmark'],games=evaluate(model,*panel,a.device,a.eval_seed,a.eval_seeds); write(a.output/f'games_{step}.json',games)
        if base is None: base=rec
        history.append(rec); write(a.output/'history.json',history); print('RESULT',json.dumps(rec),flush=True)
        save_weights(a.output/f'model_update{step}.pth',model)
        # Acquisition dominates; retention is a separate explicit gate. Elo is a tie-break only.
        retains=all(syn[k]['success']>=max(0,base['maintenance'][k]['success']-.10) for k in syn)
        mastered=all(syn[k]['success']>=.90 for k in syn)
        key=(va['safe_success'],va['success'],min(s['success'] for s in syn.values()),ct['agreement'],rec.get('benchmark',{}).get('frozen_elo',-1e9))
        if retains and mastered and (best is None or key>best):
            best=key; save_weights(a.output/'model_best.pth',model); write(a.output/'selected.json',dict(step=step,key=key))
        control_ok=ct['hole_change']<=base['controls']['hole_change']+1 and ct['survival']>=base['controls']['survival']-.10
        streak=streak+1 if va['safe_success']>=a.target and mastered and control_ok else 0
        model.train(); return streak>=2 and step>0
    if a.audit_games:
        audit=ordinary_audit(model,teacher,a); write(a.output/'ordinary_baseline.json',audit); print('ORDINARY_BASELINE',json.dumps(audit),flush=True)
    report(0)
    for step in range(1,a.updates+1):
        opt.zero_grad(set_to_none=True); total=0.
        for _ in range(a.batch):
            kind=rng.choices(('natural','control','maintenance'),(.45,.35,.20))[0]
            if kind=='natural':
                r=rng.choice(train); node=r['nodes'][0] if rng.random()<.5 else rng.choice(r['nodes'])
            elif kind=='control': node=rng.choice(controls)
            else: node=select_node(rng.choice(maintenance[rng.choice(list(maintenance))]),rng)
            loss=loss_node(model,node,a.device,a.margin,kind=='control')/a.batch
            loss.backward(); total+=loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); window.append(total)
        if step%a.report_every==0 or step==a.updates:
            if report(step): print('EARLY_STOP',step,flush=True); break
    save_weights(a.output/'model_final.pth',model)
    if a.audit_games:
        chosen=a.output/'model_best.pth'
        if not chosen.exists(): chosen=a.output/'model_final.pth'
        audit=ordinary_audit(load_multiplayer_weights(chosen,a.device),teacher,a)
        audit['checkpoint']=chosen.name; write(a.output/'ordinary_selected.json',audit); print('ORDINARY_SELECTED',json.dumps(audit),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('best_models/curriculum_v3_10000/model.pth'))
    p.add_argument('--teacher',type=Path,default=Path('best_models/s1_round_20000/model.pth'))
    p.add_argument('--output',type=Path,required=True)
    for name,value in [('train-n',40),('test-n',20),('controls',100),('min-train',12),('min-test',6),('max-probes',400),('game-cap',300),('stride',6),('depth',4),('beam',4),('width',8),('maintenance',20),('maintenance-test',15),('updates',2000),('report-every',250),('batch',4),('threads',4),('seed',75101),('live-examples',5),('eval-seeds',0),('eval-seed',151000),('audit-games',0)]:
        p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--rate',type=float,default=3e-6); p.add_argument('--margin',type=float,default=.12); p.add_argument('--target',type=float,default=.8)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--backend',choices=('native','auto','python'),default='native')
    p.add_argument('--benchmark',type=Path,default=Path('benchmarks/v1'))
    a=p.parse_args()
    if any(getattr(a,k)<=0 for k in ('train_n','test_n','controls','min_train','min_test','max_probes','game_cap','stride','depth','beam','width','maintenance','maintenance_test','updates','report_every','batch','threads')) or a.depth<2 or a.game_cap<9 or a.min_train>a.train_n or a.min_test>a.test_n or min(a.eval_seeds,a.live_examples,a.audit_games)<0 or not 0<a.rate<1 or not 0<a.target<=1 or a.margin<=0: p.error('Invalid configuration')
    run(a)

if __name__=='__main__': main()
