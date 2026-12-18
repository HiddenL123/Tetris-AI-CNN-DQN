"""V6: resumable natural TSD collection, nested scaling and sealed final evaluation.
Requires existing curriculum/legacy/run_curriculum_v4.py, curriculum/legacy/run_curriculum_v5.py and tetris_ai.
Only load trusted local banks/checkpoints (engine snapshots are pickled).
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import copy
import hashlib
import json
import random
from collections import Counter, OrderedDict
from pathlib import Path

SPLITS = ('validation', 'test', 'train')
DEFAULT_SOURCE = 'best_models/curriculum_v3_10000/model.pth'
DEFAULT_TEACHER = 'best_models/s1_round_20000/model.pth'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    import time
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf8')
    for attempt in range(6):
        try:
            tmp.replace(path); break
        except PermissionError:
            if attempt==5: raise
            time.sleep(.05*2**attempt)


def atomic_torch(path, obj):
    import torch
    tmp = path.with_suffix(path.suffix+'.tmp'); torch.save(obj, tmp); tmp.replace(path)


def read_json(path): return json.loads(path.read_text(encoding='utf8'))


def seed_all(a):
    import numpy as np
    import torch
    from tetris_ai import native_search
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads); native_search.set_backend(a.backend)


def geometry_key(env):
    # Ignore clock and opponent summaries: conservative exact board + visible queue dedup.
    b = env.player
    payload = [b.board, int(b.current_piece), None if b.held_piece is None else int(b.held_piece), list(b.queue), bool(b.hold_used)]
    return hashlib.sha256(json.dumps(payload, default=lambda x: x.tolist() if hasattr(x,'tolist') else int(x)).encode()).hexdigest()


def manifests(bank):
    return [read_json(p) for p in sorted(bank.glob('*/game_*.json'))]


def game_seed(seed, split, index):
    return int.from_bytes(hashlib.sha256(f'{seed}:{split}:{index}'.encode()).digest()[:8], 'big')


def collect(a):
    from tetris_ai.collection_io import writer_lock
    with writer_lock(a.bank.with_name(a.bank.name+'.writer.lock')):
        return collect_locked(a)


def collect_locked(a):
    import torch
    import curriculum.legacy.run_curriculum_v5 as v5
    from curriculum.legacy.run_curriculum_v4 import PROFILES
    from tetris_ai.model import load_multiplayer_weights
    from tetris_ai.multiplayer import BattleMatch
    seed_all(a)
    from tetris_ai.collection_io import board_key, next_shard_index
    excluded_boards=set()
    for path in getattr(a,'exclude_bank',[]):
        other=Bank(path,cache=1)
        for ref in other.refs['train']:
            excluded_boards.add(board_key(other.get(ref)['env'].player))
        del other
    # Verify pinned archives before loading them, including on a resumed run.
    cfg=a.bank/'collection_config.json'
    if cfg.exists():
        pinned=read_json(cfg)
        for source in pinned['sources']+[pinned['teacher']]:
            if digest(source['path'])!=source['sha256']: raise ValueError('Source archive hash changed')
    sources = [load_multiplayer_weights(p,a.device).eval().requires_grad_(False) for p in a.sources]
    teacher = load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    semantics = (teacher.observation_version, teacher.recovery_weight)
    if any((m.observation_version,m.recovery_weight)!=semantics for m in sources): raise ValueError('Source and teacher observation semantics differ')
    config = dict(seed=a.seed, sources=[dict(path=str(p),sha256=digest(p)) for p in a.sources], teacher=dict(path=str(a.teacher),sha256=digest(a.teacher)), semantics=list(semantics), depth=a.depth,beam=a.beam,width=a.width,stride=a.stride,game_cap=a.game_cap,backend=a.backend,device=a.device, max_per_game=a.max_per_game)
    a.bank.mkdir(parents=True,exist_ok=True); cfg=a.bank/'collection_config.json'
    if cfg.exists() and read_json(cfg)!=config: raise ValueError('Collection configuration changed; use a new bank')
    if not cfg.exists(): atomic_json(cfg,config)
    records=manifests(a.bank); seen={k for r in records for k in r['keys']}
    targets=dict(train=(a.train_n,a.controls),validation=(a.validation_n,a.validation_controls),test=(a.test_n,a.test_controls))
    for split in getattr(a,'split_order',SPLITS):
        folder=a.bank/split; folder.mkdir(exist_ok=True)
        old=[r for r in records if r['split']==split]; n=sum(r['positive'] for r in old); c=sum(r['controls'] for r in old)
        probes=sum(r['probes'] for r in old); index=next_shard_index(folder)
        target,ctarget=targets[split]
        while (n<target or c<ctarget) and probes<a.max_probes and index<a.max_games:
            seed=game_seed(a.seed,split,index); rng=random.Random(seed)
            source=sources[index%len(sources)]; profile=PROFILES[(index//len(sources))%len(PROFILES)]
            opponent=('balanced','aggressive','defensive')[(index//(len(sources)*len(PROFILES)))%3]
            env=BattleMatch(profile,opponent,seed,a.game_cap,player_pps=1.,recovery_weight=semantics[1],observation_version=semantics[0])
            rows=[]; controls=[]; keys=[]; counts=Counter(); local=0
            while not env.outcome and probes+local<a.max_probes and (n+len(rows)<target or c+len(controls)<ctarget):
                es=v5.items(env)
                if not es: break
                q=v5.scores(source,es,a.device)
                if env.pieces>=8 and env.pieces%a.stride==0 and env.pieces+a.depth<a.game_cap:
                    key=geometry_key(env)
                    if key not in seen and board_key(env.player) not in excluded_boards:
                        local+=1; paths=[]; reason='control_only'
                        if n+len(rows)<target and len(rows)<a.max_per_game and v5.health(env.player)[1]<18:
                            paths,reason=v5.search(env,teacher,a.device,a.depth,a.beam,a.width,rng)
                        counts[reason]+=1
                        if paths:
                            nodes=v5.replay_nodes(env,paths); _,ref,_=v5.greedy(env,teacher,a.device,len(paths[0]))
                            rows.append(dict(env=copy.deepcopy(env),reference=ref,nodes=nodes,depth=len(paths[0]),paths=paths,key=key))
                        elif c+len(controls)<ctarget and reason!='immediate':
                            controls.append(dict(states=[v[0] for _,v in es],target=v5.scores(teacher,es,a.device),env=copy.deepcopy(env),key=key,reason=reason))
                        else:
                            v5.advance(env,es[max(range(len(es)),key=q.__getitem__)]); continue
                        seen.add(key); keys.append(key)
                v5.advance(env,es[max(range(len(es)),key=q.__getitem__)])
                if len(rows)>=a.max_per_game and c+len(controls)>=ctarget: break
            stem=f'game_{index:07d}'; data=folder/(stem+'.pt')
            # Manifest is commit marker; orphan shards are retained and skipped on resume.
            atomic_torch(data,dict(rows=rows,controls=controls))
            meta=dict(split=split,index=index,seed=seed,source=index%len(sources),profile=profile,opponent=opponent,positive=len(rows),controls=len(controls),keys=keys,probes=local,reasons=dict(counts),file=str(data.relative_to(a.bank)),sha256=digest(data))
            atomic_json(folder/(stem+'.json'),meta)
            n+=len(rows); c+=len(controls); probes+=local; index+=1
            print('COLLECT',split,n,target,'controls',c,ctarget,'probes',probes,'games',index,flush=True)
        if n<target or c<ctarget:
            print('INCOMPLETE',split,n,c,'increase --max-probes/--max-games and rerun',flush=True); return
    print('BANK_READY',str(a.bank),flush=True)


class Bank:
    def __init__(self,path,cache=8):
        self.path=path; self.cache=OrderedDict(); self.limit=cache
        self.verified=set(); self.meta=manifests(path)
        if not self.meta: raise ValueError('No bank shards')
        self.refs={s:[] for s in SPLITS}; self.controls={s:[] for s in SPLITS}; self.hashes={}
        seen=set()
        for r in self.meta:
            f=r['file']; self.hashes[f]=r['sha256']
            if seen.intersection(r['keys']): raise ValueError('Duplicate root across bank')
            seen.update(r['keys'])
            self.refs[r['split']].extend((f,i,False) for i in range(r['positive']))
            self.controls[r['split']].extend((f,i,True) for i in range(r['controls']))
    def get(self,ref):
        import torch
        f,i,control=ref
        if f not in self.cache:
            p=self.path/f
            if f not in self.verified:
                if digest(p)!=self.hashes[f]: raise ValueError('Corrupt shard '+f)
                self.verified.add(f)
            self.cache[f]=torch.load(p,map_location='cpu',weights_only=False)
            if len(self.cache)>self.limit: self.cache.popitem(last=False)
        self.cache.move_to_end(f)
        return self.cache[f]['controls' if control else 'rows'][i]
    def signature(self):
        return hashlib.sha256(json.dumps(self.meta,sort_keys=True).encode()).hexdigest()


def choose(refs,n,seed):
    refs=list(refs); random.Random(seed).shuffle(refs)
    if n>len(refs): raise ValueError(f'Requested {n}, available {len(refs)}')
    return refs[:n] if n else refs


def aggregate(bank,refs,model,device,control=False):
    import curriculum.legacy.run_curriculum_v5 as v5
    from curriculum.legacy.run_curriculum_v4 import node_metrics
    total=Counter(); gaps=[]
    for ref in refs:
        r=bank.get(ref)
        out=(v5.control_score if control else v5.natural_score)(model,[r],device)
        for k,v in out.items():
            if k!='n': total[k]+=v
        if not control:
            _,gap=node_metrics(model.batch_predict(r['nodes'][0]['states'],device),r['nodes'][0]['valid'])
            if gap is not None: gaps.append(gap)
    n=len(refs)
    return dict(n=n,**{k:v/n for k,v in total.items()},**({'root_gap':sum(gaps)/len(gaps) if gaps else None} if not control else {})) if n else dict(n=0)


def weight_save(path,model):
    atomic_torch(path,dict(format_version=model.observation_version,architecture=model.architecture,model_config=getattr(model,'model_config',{}),recovery_weight=model.recovery_weight,state_dict=model.state_dict()))


def train(a):
    import torch
    import time
    import shutil
    import os
    from curriculum.diagnostics.acquisition_metrics import selection_key, measure, transitions, preserve_rng
    import curriculum.legacy.run_curriculum_v5 as v5
    from tetris_ai.model import load_multiplayer_weights
    seed_all(a); bank=Bank(a.bank,a.cache); config=read_json(a.bank/'collection_config.json')
    model=load_multiplayer_weights(a.weights,a.device)
    if [model.observation_version,model.recovery_weight]!=config['semantics']: raise ValueError('Bank/model observation semantics differ')
    refs=choose(bank.refs['train'],a.train_n,a.seed); val=choose(bank.refs['validation'],a.eval_n,a.seed+1)
    tr_eval=choose(refs,min(len(refs),a.eval_n),a.seed+2); controls=bank.controls['train']; cv=choose(bank.controls['validation'],min(a.eval_n,len(bank.controls['validation'])),a.seed+3)
    if not refs or not val or (a.retention and not controls): raise ValueError('Missing training/validation/control data')
    opt=torch.optim.Adam(model.parameters(),lr=a.rate); rng=random.Random(a.seed+500)
    settings=dict(bank=bank.signature(),weights=digest(a.weights),train_n=len(refs),eval_n=a.eval_n,seed=a.seed,batch=a.batch,rate=a.rate,margin=a.margin,root_probability=a.root_probability,retention=a.retention,device=a.device,backend=a.backend)
    a.output.mkdir(parents=True,exist_ok=True); state=a.output/'training_state.pt'; start=0; history=[]; best=None
    if not a.resume and any(a.output.iterdir()): raise FileExistsError('Output is not empty; use --resume or new output')
    guided = None
    if getattr(a,'guided_controls',None):
        if getattr(a,'flexible_app',False):
            if getattr(a,'comparison_arm',None):
                from curriculum.comparison import Comparison
                guided = Comparison(a,bank,refs,model)
            else:
                from curriculum.flexible import Flexible
                guided = Flexible(a,bank,refs,model)
            eligible=[ref for group in guided.groups.values() for ref in group]
            tr_eval=choose(eligible,min(len(eligible),a.eval_n),a.seed+2)
        else:
            from curriculum.guided import Guided
            guided = Guided(a,bank,refs,model)
        settings['guided'] = guided.settings
    head = guided.head if guided else None
    if head is not None:
        opt.add_param_group(dict(params=head.parameters(),lr=a.head_lr))
    if a.resume:
        ck=torch.load(state,map_location='cpu',weights_only=False)
        if ck['settings']!=settings: raise ValueError('Resume settings changed')
        if head is not None: head.load_state_dict(ck['spatial_head'])
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); rng.setstate(ck['rng']); torch.set_rng_state(ck['torch_rng']);
        if a.device=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
        start=ck['step']; history=ck['history']; best=ck['best']
        if getattr(a,'flexible_app',False): guided.restore_report(history)
        if getattr(a,'comparison_arm',None): guided.restore_state(ck['comparison_state'])
    atomic_json(a.output/'config.json',settings)
    updates=a.updates or max(1,round(a.epochs*len(refs)/a.batch)); window=[]
    if updates<start: raise ValueError('Target updates below resumed step')
    priority=getattr(a,'selection_priority','safe')
    def checkpoint_key(rec):
        if getattr(a,'flexible_app',False):
            v=rec['flexible']['validation']
            return (v['app_safe_success'],rec['validation']['safe_success'],v['actual_app'])
        return selection_key(rec,priority)
    best=max((checkpoint_key(r) for r in history),default=None)
    started=time.monotonic(); last_report=start
    def status(step,phase):
        atomic_json(a.output/'status.json',dict(pid=os.getpid(),phase=phase,step=step,target_updates=updates,
            resumed_from=start,seconds_since_resume=round(time.monotonic()-started,1),
            updates_per_second=(step-start)/max(time.monotonic()-started,.001),last_checkpoint=last_report,
            cuda_reserved_mb=round(torch.cuda.memory_reserved()/2**20,1) if a.device=='cuda' else 0))
    status(start,'resumed' if a.resume else 'starting')
    print('TRAIN_START',json.dumps(dict(step=start,target=updates,resume=a.resume,selection=priority)),flush=True)
    def report(step):
        nonlocal best,last_report
        status(step,'evaluating')
        model.eval(); rec=dict(step=step,root_draws_per_puzzle=step*a.batch*(1-a.retention)/len(refs),loss=sum(window)/len(window) if window else None)
        if guided:
            rec['guided'] = guided.metrics()
            if getattr(a,'trajectory_mode',False) or getattr(a,'flexible_app',False):
                rec.pop('root_draws_per_puzzle')
                rec['trajectory_mode'] = True
            else:
                rec['mean_tactical_draws_per_puzzle'] = rec.pop('root_draws_per_puzzle')
        window.clear()
        with torch.inference_mode():
            rec['train']=aggregate(bank,tr_eval,model,a.device); rec['validation']=aggregate(bank,val,model,a.device); rec['controls']=aggregate(bank,cv,model,a.device,True)
        if getattr(a,'flexible_app',False):
            rec['flexible']=guided.report(model,a,cv,val)
        for name in ('train','validation'):
            for metric in ('success','safe_success','known_first'):
                rec[name][metric+'_count']=round(rec[name][metric]*rec[name]['n'])
        if getattr(a,'detailed_metrics',False):
            with preserve_rng(), torch.inference_mode():
                details=dict(step=step,train=measure(bank,tr_eval,model,a.device),
                             validation=measure(bank,val,model,a.device),controls=measure(bank,cv,model,a.device,True))
            previous=a.output/'diagnostics_latest.json'
            if previous.exists():
                old=read_json(previous)
                details['validation_changes']=transitions(old['validation']['per_puzzle'],details['validation']['per_puzzle'])
            atomic_json(a.output/f'diagnostics_update{step}.json',details); atomic_json(previous,details)
        history.append(rec); key=checkpoint_key(rec)
        if best is None or key>tuple(best):
            best=key; weight_save(a.output/'model_best.pth',model); atomic_json(a.output/'selected.json',dict(step=step,key=key))
        weight_save(a.output/f'model_update{step}.pth',model)
        checkpoint = dict(settings=settings,step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [],history=history,best=best)
        if head is not None: checkpoint['spatial_head'] = head.state_dict()
        if getattr(a,'comparison_arm',None): checkpoint['comparison_state'] = guided.extra_state()
        atomic_torch(state,checkpoint)
        if step%5000==0:
            milestone=a.output/f'training_state_update{step}.pt'
            if not milestone.exists(): shutil.copy2(state,milestone)
        references={}
        for name,key_fn in [('best_natural',lambda r:selection_key(r,'success')),
                            ('best_natural_safe',lambda r:selection_key(r,'safe')),
                            ('best_external',lambda r:tuple(r['train'][k] for k in ('success','safe_success','known_first')))]:
            chosen=max(history,key=key_fn); references[name]=dict(step=chosen['step'],path=f"model_update{chosen['step']}.pth",key=key_fn(chosen))
        if getattr(a,'flexible_app',False):
            chosen=max(history,key=checkpoint_key)
            references['best_app']=dict(step=chosen['step'],path=f"model_update{chosen['step']}.pth",key=checkpoint_key(chosen))
        references['latest']=dict(step=step,path=f'model_update{step}.pth')
        atomic_json(a.output/'checkpoint_references.json',references)
        last_report=step;status(step,'training' if step<updates else 'complete')
        atomic_json(a.output/'history.json',history); print('RESULT',json.dumps(rec),flush=True); model.train()
    if not a.resume: report(0)
    model.train()
    # Sample roots uniformly; LRU bounds memory.
    for step in range(start+1,updates+1):
        opt.zero_grad(set_to_none=True); total=0.
        if guided:
            total = guided.update(model,rng,a)
        else:
            for _ in range(a.batch):
                control=rng.random()<a.retention
                row=bank.get(rng.choice(controls if control else refs))
                node=row if control else (row['nodes'][0] if rng.random()<a.root_probability else rng.choice(row['nodes'][1:] or row['nodes']))
                loss=v5.loss_node(model,node,a.device,a.margin,control)/a.batch; loss.backward(); total+=loss.item()
        if not __import__('math').isfinite(total): raise FloatingPointError('Nonfinite training loss')
        if head is not None: torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); window.append(total)
        if step%a.report_every==0 or step==updates: report(step)
        elif step%25==0: status(step,'training')
    weight_save(a.output/'model_final.pth',model)
    atomic_json(a.output/'history.json',history);status(updates,'complete')


def audit(a):
    # Exact-observation conflicts, not an exhaustive search of unknown alternatives.
    from curriculum.legacy.run_curriculum_v4 import fingerprint
    bank=Bank(a.bank,a.cache); refs=choose(bank.refs['train'],a.train_n,a.seed); labels={}; conflicts=0; duplicates=0; nodes=0; unknown=0; depth=Counter()
    for ref in refs:
        r=bank.get(ref); depth[r['depth']]+=1
        for node in r['nodes']:
            nodes+=1; key=fingerprint(node); valid=frozenset(node['valid']); unknown+=len(node['states'])-len(valid)
            if key in labels:
                duplicates+=1; conflicts+=int(labels[key]!=valid); labels[key]=labels[key]|valid
            else: labels[key]=valid
    result=dict(roots=len(refs),nodes=nodes,depths=dict(depth),duplicate_observations=duplicates,differing_certified_sets=conflicts,uncertified_candidate_occurrences=unknown,note='Uncertified is not proven impossible; differing sets may reflect hidden state or search coverage.')
    print('AUDIT',json.dumps(result),flush=True)
    if a.output: atomic_json(a.output,result)


def evaluate(a):
    import torch
    from tetris_ai.model import load_multiplayer_weights
    seed_all(a); bank=Bank(a.bank,a.cache); model=load_multiplayer_weights(a.weights,a.device).eval()
    if a.output.exists(): raise FileExistsError(a.output)
    with torch.inference_mode():
        result=dict(weights=str(a.weights),split=a.split,positive=aggregate(bank,bank.refs[a.split],model,a.device),controls=aggregate(bank,bank.controls[a.split],model,a.device,True))
    a.output.parent.mkdir(parents=True,exist_ok=True); atomic_json(a.output,result); print('EVALUATION',json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    def common(name):
        q=sub.add_parser(name); q.add_argument('--bank',type=Path,required=True); q.add_argument('--seed',type=int,default=75101); q.add_argument('--device',choices=['cpu','cuda'],default='cuda'); q.add_argument('--backend',choices=['native','auto','python'],default='native'); q.add_argument('--threads',type=int,default=4); q.add_argument('--cache',type=int,default=8); return q
    c=common('collect'); c.add_argument('--sources',nargs='+',type=Path,default=[Path(DEFAULT_SOURCE),Path(DEFAULT_TEACHER),Path('best_models/s1_round_5000/model.pth')]); c.add_argument('--teacher',type=Path,default=Path(DEFAULT_TEACHER))
    c.add_argument('--split-order',nargs=3,choices=SPLITS,default=list(SPLITS),help='Scheduling only; each split keeps its original seed stream')
    c.add_argument('--exclude-bank',nargs='*',type=Path,default=[],help='Exclude training-board geometry from these frozen banks in every new split')
    for k,v in [('train-n',5000),('validation-n',500),('test-n',500),('controls',1500),('validation-controls',250),('test-controls',250),('depth',4),('beam',4),('width',8),('stride',6),('game-cap',300),('max-per-game',4),('max-probes',250000),('max-games',100000)]: c.add_argument('--'+k,type=int,default=v)
    t=common('train'); t.add_argument('--weights',type=Path,default=Path(DEFAULT_SOURCE)); t.add_argument('--output',type=Path,required=True); t.add_argument('--resume',action='store_true')
    t.add_argument('--detailed-metrics',action='store_true',help='Per-puzzle outcomes, certified-path depth diagnostics and Q magnitudes; no training changes')
    t.add_argument('--selection-priority',choices=['safe','success'],default='safe',help='Checkpoint selection only; success uses safety then certified first action as tie breakers')
    t.add_argument('--guided-controls',type=Path,help='Use this bank’s training controls for frozen source Q preservation and sample 8 stratified advanced examples per update')
    t.add_argument('--anchor-count',type=int,default=1024,help='Ordinary training positions scored by the frozen source in guided mode')
    t.add_argument('--anchor-weight',type=float,default=5.,help='Multiplier on centered ordinary-play Smooth L1 loss in guided mode')
    t.add_argument('--spatial-weight',type=float,default=0.,help='Auxiliary future T-pivot cross entropy in guided mode (default off)')
    t.add_argument('--head-lr',type=float,default=3e-4,help='Learning rate of the optional training-only spatial head')
    t.add_argument('--hard-demo-pool',type=int,default=1,help='Guided mode: candidate root samples per mined slot; 1 preserves uniform sampling')
    t.add_argument('--hard-demo-slots',type=int,default=2,help='Number of the four root slots to mine each update (1–4; ignored in trajectory mode)')
    t.add_argument('--trajectory-mode',action='store_true',help='Train all prefixes of one complete certified path per update; family-balanced teacher forcing')
    t.add_argument('--flexible-app',action='store_true',help='APP-equivalent complete trajectories with bounded alternative rollouts')
    t.add_argument('--app-tolerance',type=float,default=.05)
    t.add_argument('--flex-probes',type=int,default=2,help='Maximum alternative rollout probes per trajectory')
    t.add_argument('--flex-calibration',type=int,default=20,help='Fixed calibration roots per setup category')
    t.add_argument('--unknown-weight',type=float,default=2.,help='Centered frozen score preservation on uncertified moves')
    t.add_argument('--comparison-arm',choices=['A','B','C'],help='Matched ranking / APP alternative / suffix progression experiment; requires flexible APP')
    t.add_argument('--suffix-threshold',type=float,default=.8)
    t.add_argument('--suffix-family-floor',type=float,default=.6)
    for k,v in [('train-n',1000),('eval-n',200),('epochs',40),('updates',0),('batch',8),('report-every',1000)]: t.add_argument('--'+k,type=int,default=v)
    for k,v in [('rate',1e-5),('margin',.12),('root-probability',.5),('retention',0.)]: t.add_argument('--'+k,type=float,default=v)
    u=common('audit'); u.add_argument('--train-n',type=int,default=0); u.add_argument('--output',type=Path)
    e=common('evaluate'); e.add_argument('--weights',type=Path,required=True); e.add_argument('--output',type=Path,required=True); e.add_argument('--split',choices=['validation','test'],default='validation')
    a=p.parse_args()
    if a.command=='collect' and set(a.split_order)!=set(SPLITS): p.error('--split-order must include each split exactly once')
    if min(a.threads,a.cache)<=0: p.error('Positive threads/cache required')
    if a.command=='collect' and (min(a.train_n,a.validation_n,a.test_n,a.depth-1,a.beam,a.width,a.stride,a.game_cap-8,a.max_per_game,a.max_probes,a.max_games)<=0 or min(a.controls,a.validation_controls,a.test_controls)<0): p.error('Invalid collection settings')
    if a.command=='train' and (min(a.train_n,a.eval_n,a.epochs,a.batch,a.report_every)<=0 or a.updates<0 or not 0<=a.retention<1 or not 0<=a.root_probability<=1 or min(a.rate,a.margin)<=0): p.error('Invalid training settings')
    if a.command=='train' and a.guided_controls and (a.anchor_count<4 or not 0<a.anchor_weight<float('inf')):
        p.error('Guided training requires at least four anchors and a positive finite weight')
    if a.command=='train' and (not 0<=a.spatial_weight<float('inf') or (a.spatial_weight and
            (not a.guided_controls or not 0<a.head_lr<float('inf')))):
        p.error('Use a nonnegative finite spatial weight with guided controls and a positive head LR')
    if a.command=='train' and (not 1<=a.hard_demo_pool<=8 or not 1<=a.hard_demo_slots<=4
            or (a.hard_demo_pool>1 and not a.guided_controls)):
        p.error('Hard mining requires guided controls, pool 1–8, slots 1–4')
    if a.command=='train' and a.trajectory_mode and (not a.guided_controls or a.spatial_weight):
        p.error('Trajectory mode requires guided controls and no spatial auxiliary head')
    if a.command=='train' and a.flexible_app and (not a.guided_controls or a.trajectory_mode
            or a.spatial_weight or a.retention or a.hard_demo_pool!=1
            or not 0<=a.app_tolerance<=1 or not 1<=a.flex_probes<=8
            or a.flex_calibration<1 or not 0<=a.unknown_weight<float('inf')):
        p.error('Flexible APP requires guided controls, no legacy trajectory/spatial/retention/mining mode, and valid flexible parameters')
    if a.command=='train' and a.comparison_arm and (not a.flexible_app or not 0<a.rate<=3e-6
            or not 0<=a.suffix_family_floor<=a.suffix_threshold<=1):
        p.error('Comparison requires flexible APP, safe Adam rate and valid progression thresholds')
    globals()[a.command](a)


if __name__=='__main__': main()
