"""Frozen MCTS teacher -> DQN student; reusable public-state dataset for V2.

Collection and learning are separate commands. No archive writes, automatic
promotion, private bag observation, or changes to production DDQN.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.run_curriculum_v6 import atomic_json
from rl.run_train import save_weights
from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, blind_states
from tetris_ai.collection_io import writer_lock
from tetris_ai.mcts_search import EvaluationCache, choose
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES

DEFAULT_TEACHER=Path('best_models/opens_recovery_20000/model.pth')
SPLITS=('train','validation','test')


def engine(reroot=True):
    native.set_backend('native');native.set_engine('fast')
    native.configure_v12(native.V12_FEATURES,'fp32')
    native.configure_v13(native.V13_FEATURES)
    native.configure_packed(True);native.configure_arena(True)
    native.configure_full(True);native.configure_reroot(reroot)
    return native.engine_config()


def public_state(b,tracker):
    # Only observable data. Never serialize the simulator or its private RNG/bag.
    return dict(current=int(b.current_piece),hold=int(b.held_piece),queue=list(b.queue),
        bag_remaining=sorted(tracker.remaining),pose=list(b.current_pos),rotation=int(b.current_rotation),
        last_move=b.last_move,hold_used=bool(b.hold_used),combo=int(b.combo),b2b=int(b.back_to_back),
        pending=[[int(p.lines),float(p.due)] for p in b.pending],clock=float(b.clock),
        rate=float(b.placement_rate),next_lock_clock=getattr(b,'next_lock_clock',None),
        rules=asdict(b.rules),garbage_queue=list(b.garbage_queue),last_lines=int(b.last_lines),
        last_spin=b.last_spin,last_attack=int(b.last_attack),recovery_weight=float(b.recovery_weight),
        observation_version=int(b.observation_version))


def write_game(path,rows,game):
    if path.exists():raise FileExistsError(path)
    offsets=[0];roots=[];root_offsets=[0]
    for r in rows:
        offsets.append(offsets[-1]+len(r['q']))
        roots.append(r['roots']);root_offsets.append(root_offsets[-1]+len(r['roots']))
    # All indices in each row are local to that position.
    # A killed collection leaves only an ignored unique temporary file.
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as f:
        tmp=Path(f.name)
        np.savez_compressed(f,offsets=np.asarray(offsets,np.int64),
            root_offsets=np.asarray(root_offsets,np.int64),
            board=np.stack([r['board'] for r in rows]),
            after=np.concatenate([r['after'] for r in rows]),
            scalars=np.concatenate([r['scalars'] for r in rows]),
            features=np.concatenate([r['features'] for r in rows]),
            actions=np.concatenate([r['actions'] for r in rows]),
            q=np.concatenate([r['q'] for r in rows]),
            roots=np.concatenate(roots),scores=np.concatenate([r['scores'] for r in rows]),
            scenario_scores=np.concatenate([r['scenario_scores'] for r in rows]),
            meta=np.asarray(json.dumps([r['meta'] for r in rows])),
            game=np.asarray(json.dumps(game)))
    tmp.replace(path)


def read_game(path):
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    meta=json.loads(str(a['meta']));game=json.loads(str(a['game']))
    result=[]
    for i,m in enumerate(meta):
        lo,hi=a['offsets'][i:i+2];rl,rh=a['root_offsets'][i:i+2]
        row=dict(board=a['board'][i],after=a['after'][lo:hi],scalars=a['scalars'][lo:hi],
            features=a['features'][lo:hi],actions=a['actions'][lo:hi],q=a['q'][lo:hi],
            roots=a['roots'][rl:rh],scores=a['scores'][rl:rh],scenario_scores=a['scenario_scores'][rl:rh],meta=m)
        n=len(row['q']);k=len(row['roots'])
        if not n or not k or len(set(row['roots']))!=k or min(row['roots'])<0 or max(row['roots'])>=n:
            raise ValueError(f'Invalid roots in {path}')
        if not (row['after'].shape==(n,20,10) and row['board'].shape==(22,10)
                and row['scalars'].shape[0]==n and row['features'].shape==(n,5)
                and row['actions'].shape==(n,5) and len(row['scores'])==k
                and row['scenario_scores'].shape[0]==k
                and all(np.isfinite(row[x]).all() for x in ('q','scores','scenario_scores','scalars','features'))):
            raise ValueError(f'Invalid arrays in {path}')
        result.append(row)
    return result,game


def collect_game(a,teacher,split,episode,count):
    split_index=SPLITS.index(split)
    seed=a.seed+split_index*100000+episode
    rr=random.Random(seed+50000000)
    profile=list(PROFILES)[episode%len(PROFILES)]
    style=('balanced','aggressive','defensive')[(episode//len(PROFILES))%3]
    env=BattleMatch(profile,style,seed=seed,max_pieces=a.cap,
        observation_version=teacher.observation_version,recovery_weight=teacher.recovery_weight)
    b=env.player;tracker=PublicBagTracker(b.current_piece,b.queue);cache=EvaluationCache(128)
    rows=[]
    with torch.inference_mode():
        while not env.outcome and len(rows)<count:
            entries=list(env.get_next_states().items())
            if not entries:raise RuntimeError('No legal actions in live match')
            obs=[v[0] for _,v in entries]
            q=np.asarray(teacher.batch_predict(blind_states(obs),a.device),np.float32)
            width=a.wide_roots if rr.random()<a.wide_fraction else a.roots
            search_seed=seed*1000+env.pieces
            index,info=choose(b,entries,teacher,tracker,a.device,depth=a.depth,root_width=width,
                scenarios=a.scenarios,simulations=a.simulations,batch_size=a.inference_batch,
                seed=search_seed,cache=cache,root_backup='max')
            if info.get('implementation')!='native_full' or info['completed_rounds']!=a.simulations:
                raise RuntimeError('Expected complete native teacher search')
            roots=np.asarray(info['roots'],np.int32)
            scores=np.asarray(info['scores'],np.float32)
            scenarios=np.asarray([d['scenario_values'] for d in info['root_details']],np.float32)
            if (scenarios.shape!=(len(roots),a.scenarios) or len(scores)!=len(roots)
                    or index not in roots or info['baseline'] not in roots
                    or not np.isfinite(q).all() or not np.isfinite(scores).all() or not np.isfinite(scenarios).all()):
                raise RuntimeError('Unexpected teacher root report')
            # Most states follow the stronger teacher; a minority follow the
            # greedy policy to broaden the visited-state distribution.
            played=index if rr.random()<a.teacher_fraction else int(info['baseline'])
            action,(_,seq)=entries[played]
            draws=1+int(action[2] and b.held_piece==-1)
            state=public_state(b,tracker)
            row=dict(board=np.asarray(b.board,np.uint8).copy(),
                after=np.asarray([s[0] for s in obs],np.uint8),
                scalars=np.asarray([s[1] for s in obs],np.float32),
                features=np.asarray([s[2] for s in obs],np.float32),
                actions=np.asarray([(p[0],p[1],r,int(h),int(last=='rotate'))
                                    for (p,r,h,last),_ in entries],np.int32),
                q=q,roots=roots,scores=scores,scenario_scores=scenarios,
                meta=dict(public=state,position=env.pieces,search_seed=search_seed,
                    baseline=int(info['baseline']),teacher=int(index),played=int(played),
                    paths=[''.join(v[1]) for _,v in entries],
                    last_moves=[k[3] for k,_ in entries],
                    completed_rollouts=int(info['completed_rollouts']),elapsed_ms=float(info['elapsed_ms'])))
            reward,done=env.step(action,seq,mode='realistic')
            row['meta'].update(reward=float(reward),base_reward=float(env.last_reward_parts['base']),
                recovery_reward=float(env.last_reward_parts['recovery']),done=bool(done),
                actual_generated=int(b.last_attack),actual_sent=int(b.last_sent),
                actual_cancelled=int(b.last_cancelled),actual_lines=int(b.last_lines),actual_spin=b.last_spin)
            rows.append(row)
            if not done:tracker.advance(b.queue,draws)
    if not rows:raise RuntimeError('Empty episode')
    game=dict(split=split,episode=episode,seed=seed,profile=profile,opponent=style,
              outcome=env.outcome or 'collection_cut',positions=len(rows),metrics=env.metrics())
    # Never call a collection-budget cut a terminal return.
    if env.outcome is not None:
        z=0.
        for row in reversed(rows):
            z=row['meta']['base_reward']+.99*z
            row['meta']['observed_base_return']=z
    return rows,game


def collect(a):
    conf=engine()
    source=digest(a.teacher)
    teacher=load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    if digest(a.teacher)!=source or getattr(teacher,'algorithm',None)=='ppo':raise ValueError('Invalid teacher')
    target={'train':a.positions-a.validation-a.test,'validation':a.validation,'test':a.test}
    protocol=dict(schema=1,teacher=str(a.teacher),teacher_sha256=source,architecture=teacher.architecture,
        observation_version=teacher.observation_version,recovery_weight=teacher.recovery_weight,
        engine=conf,targets=target,seed=a.seed,cap=a.cap,depth=a.depth,roots=a.roots,
        wide_roots=a.wide_roots,wide_fraction=a.wide_fraction,scenarios=a.scenarios,
        simulations=a.simulations,inference_batch=a.inference_batch,teacher_fraction=a.teacher_fraction,
        device=a.device,threads=a.threads,root_backup='max',opponent_mask='20:23')
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    with writer_lock(a.output/'writer.lock'):
        p=a.output/'protocol.json'
        if a.resume:
            if json.loads(p.read_text())!=protocol:raise ValueError('Collection protocol changed')
        else:atomic_json(p,protocol)
        manifest=[]
        for split in SPLITS:
            folder=a.output/split;folder.mkdir(exist_ok=True)
            n=0;episode=0
            for file in sorted(folder.glob('game_*.npz')):
                rows,g=read_game(file)
                if g['split']!=split or g['episode']!=episode or g['seed']!=a.seed+SPLITS.index(split)*100000+episode:
                    raise ValueError('Unexpected saved episode')
                n+=len(rows);episode+=1
                manifest.append(dict(file=str(file.relative_to(a.output)),sha256=digest(file),**g))
            if n>target[split]:raise ValueError('Saved split exceeds budget')
            while n<target[split]:
                rows,g=collect_game(a,teacher,split,episode,target[split]-n)
                file=folder/f'game_{episode:06d}.npz';write_game(file,rows,g)
                manifest.append(dict(file=str(file.relative_to(a.output)),sha256=digest(file),**g))
                n+=len(rows);episode+=1
                atomic_json(a.output/'progress.json',dict(split=split,positions=n,target=target[split],episodes=episode))
                print('COLLECT',split,n,'/',target[split],g['outcome'],flush=True)
        if digest(a.teacher)!=source:raise ValueError('Teacher changed during collection')
        atomic_json(a.output/'manifest.json',dict(complete=True,games=manifest))
        print('Collection complete:',a.output,flush=True)


def load_bank(folder):
    protocol=json.loads((folder/'protocol.json').read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    if protocol['schema']!=1 or not manifest['complete']:raise ValueError('Incomplete bank')
    splits={k:[] for k in SPLITS};seeds=set();paths=set()
    for g in manifest['games']:
        from tetris_ai.portable_paths import relative_path
        p=folder/relative_path(g['file'])
        if g['file'] in paths or g['seed'] in seeds or digest(p)!=g['sha256']:raise ValueError('Bank identity mismatch')
        paths.add(g['file']);seeds.add(g['seed'])
        rows,game=read_game(p)
        if game!={k:v for k,v in g.items() if k not in ('file','sha256')}:
            raise ValueError('Game metadata mismatch')
        splits[game['split']].extend(rows)
    if {k:len(v) for k,v in splits.items()}!=protocol['targets']:raise ValueError('Split count mismatch')
    return protocol,splits


def confident_pairs(row,gap):
    """Compare only searched roots; require all sampled scenarios to agree."""
    s=row['scores'];v=row['scenario_scores']
    diff=s[:,None]-s[None,:]
    mask=(diff>=gap)&np.all(v[:,None,:]>v[None,:,:],axis=2)
    i,j=np.nonzero(mask)
    return i,j,diff[i,j]


def tensors(row,device,indices=None):
    ix=slice(None) if indices is None else indices
    b=torch.as_tensor(row['after'][ix],device=device,dtype=torch.float32).unsqueeze(1)
    s=torch.as_tensor(row['scalars'][ix].copy(),device=device,dtype=torch.float32)
    s[:,20:23]=0
    f=torch.as_tensor(row['features'][ix],device=device,dtype=torch.float32)
    return b,s,f


def loss_terms(pred,row,gap,margin,temperature):
    i,j,delta=confident_pairs(row,gap)
    if not len(i):return None
    ii=torch.as_tensor(i,device=pred.device);jj=torch.as_tensor(j,device=pred.device)
    difference=pred[ii]-pred[jj]
    rank=F.relu(margin-difference).mean()
    # Relative values only, not raw optimistic MCTS returns. Clip extreme
    # gaps, to avoid teaching a misleading absolute scale from sparse search.
    target=torch.as_tensor(np.minimum(delta,.5),device=pred.device,dtype=pred.dtype)
    relative=F.smooth_l1_loss(difference,target,beta=temperature)
    # Common Q offset only, not an old-action ranking/retention objective.
    offset=(pred.mean()-float(row['q'][row['roots']].mean())).square()
    return rank+.25*relative+.01*offset


def summarize_predictions(rows,predict,gap):
    sums=dict(top=0,regret=0.,pairs=0,correct_pairs=0,changed=0,correct_changed=0,
              global_covered=0,global_best=0,global_regret=0.,n=0)
    for row in rows:
        q=np.asarray(predict(row));roots=row['roots'];score=row['scores']
        p=q[roots];teacher=int(score.argmax());choice=int(p.argmax())
        sums['n']+=1;sums['top']+=int(choice==teacher)
        sums['regret']+=float(score[teacher]-score[choice])
        i,j,_=confident_pairs(row,gap)
        sums['pairs']+=len(i);sums['correct_pairs']+=int(np.sum(p[i]>p[j]))
        # Corrected greedy-vs-teacher pair is only labelled when confident.
        base=np.flatnonzero(roots==row['meta']['baseline'])
        if len(base) and any((int(x)==teacher and int(y)==base[0]) for x,y in zip(i,j)):
            sums['changed']+=1;sums['correct_changed']+=int(p[teacher]>p[base[0]])
        global_choice=int(q.argmax());found=np.flatnonzero(roots==global_choice)
        if len(found):
            sums['global_covered']+=1;sums['global_best']+=int(found[0]==teacher)
            sums['global_regret']+=float(score[teacher]-score[found[0]])
    def ratio(a,b):return sums[a]/sums[b] if sums[b] else None
    return dict(positions=sums['n'],searched_top_agreement=ratio('top','n'),
        searched_mean_regret=ratio('regret','n'),confident_pairs=sums['pairs'],
        confident_pair_accuracy=ratio('correct_pairs','pairs'),changed_cases=sums['changed'],
        changed_pair_accuracy=ratio('correct_changed','changed'),
        global_choice_searched_fraction=ratio('global_covered','n'),
        global_exact_teacher_fraction=ratio('global_best','n'),
        global_mean_regret_when_searched=ratio('global_regret','global_covered'))


def measure(model,rows,device,gap):
    model.eval()
    with torch.no_grad():
        return summarize_predictions(rows,lambda r:model(*tensors(r,device)).flatten().cpu().numpy(),gap)


def train(a):
    protocol,bank=load_bank(a.bank)
    teacher_path=a.teacher or Path(protocol['teacher'])
    if digest(teacher_path)!=protocol['teacher_sha256']:raise ValueError('Teacher weights do not match bank')
    model=load_multiplayer_weights(teacher_path,a.device)
    if (model.architecture,model.observation_version,model.recovery_weight)!=(protocol['architecture'],
          protocol['observation_version'],protocol['recovery_weight']):raise ValueError('Model/observation mismatch')
    rows=[r for r in bank['train'] if len(confident_pairs(r,a.gap)[0])]
    corrected=[r for r in rows if r['meta']['teacher']!=r['meta']['baseline']]
    if not rows:raise ValueError('No confident search preferences in training bank')
    a.output.mkdir(parents=True,exist_ok=False)
    conf=dict(bank=str(a.bank),bank_manifest_sha256=digest(a.bank/'manifest.json'),
        teacher_sha256=protocol['teacher_sha256'],rate=a.rate,updates=a.updates,
        batch_positions=a.batch,gap=a.gap,margin=a.margin,temperature=a.temperature,
        seed=a.seed,device=a.device,threads=a.threads,eligible=len(rows),disagreement=len(corrected),
        loss='scenario-consistent pairwise hinge + 0.25 clipped relative Huber + 0.01 common offset',
        td=False,observation_mask='20:23')
    atomic_json(a.output/'protocol.json',conf)
    opt=torch.optim.Adam(model.parameters(),lr=a.rate)
    rng=random.Random(a.seed)
    history=[]
    def report(step,loss=None):
        val=measure(model,bank['validation'],a.device,a.gap)
        rec=dict(update=step,loss=loss,validation=val)
        history.append(rec);atomic_json(a.output/'history.json',history)
        if step:save_weights(a.output/f'model_update{step}.pth',model)
        print('DISTILL',json.dumps(rec),flush=True)
    with writer_lock(a.output/'writer.lock'):
        baseline_test=measure(model,bank['test'],a.device,a.gap)
        report(0)
        losses=[]
        for step in range(1,a.updates+1):
            model.train();opt.zero_grad(set_to_none=True)
            total=0.
            for i in range(a.batch):
                # Half uniform confident states, half disagreement-prioritized.
                row=rng.choice(corrected if corrected and i%2 else rows)
                pred=model(*tensors(row,a.device,row['roots'])).flatten()
                loss=loss_terms(pred,row,a.gap,a.margin,a.temperature)
                if loss is None or not torch.isfinite(loss):raise FloatingPointError('Invalid loss')
                (loss/a.batch).backward();total+=float(loss.detach())/a.batch
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(total)
            if step%a.report_every==0 or step==a.updates:
                report(step,float(np.mean(losses)));losses.clear()
        save_weights(a.output/'model_final.pth',model.eval())
        final_test=measure(model,bank['test'],a.device,a.gap)
        atomic_json(a.output/'test.json',dict(source=baseline_test,student=final_test,
            note='Independent game split; unsearched actions are not assigned a search score. No gameplay claim.'))
        print('TEST',json.dumps(dict(source=baseline_test,student=final_test)),flush=True)


def panel(a):
    from evaluation.training_panel import training_panel,evaluate_panel
    from collections import Counter
    engine()
    original=load_multiplayer_weights(a.model,a.device).eval().requires_grad_(False)
    class Blind(torch.nn.Module):
        def __init__(self,model):
            super().__init__();self.model=model
            self.recovery_weight=model.recovery_weight;self.observation_version=model.observation_version
        def batch_predict(self,states,device):
            return self.model.batch_predict(blind_states(states),device)
    model=Blind(original).eval()
    roster=training_panel()
    a.output.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output/'protocol.json',dict(model=str(a.model),sha256=digest(a.model),roster=roster,
        seed=a.seed,episodes=a.episodes,cap=a.cap,engine=native.engine_config(),opponent_blind=True))
    games=evaluate_panel(model,roster,a.episodes,a.seed,a.cap,1.,track_offense=True)
    c=Counter(g['outcome'] for g in games);n=sum(g['pieces'] for g in games)
    summary=dict(games=len(games),wins=c['win'],losses=c['loss'],caps=c['capped'],draws=c['draw'],
        decided_win_rate=c['win']/(c['win']+c['loss']) if c['win']+c['loss'] else None,
        generated_app=sum(g['generated'] for g in games)/max(1,n),
        sent_app=sum(g['sent'] for g in games)/max(1,n),
        peak_holes=float(np.mean([g['peak_holes'] for g in games])),
        tetris_per100=100*sum(g.get('tetris',0) for g in games)/max(1,n),
        tsd_per100=100*sum(g.get('full_2',0) for g in games)/max(1,n),
        tst_per100=100*sum(g.get('full_3',0) for g in games)/max(1,n))
    atomic_json(a.output/'games.json',games);atomic_json(a.output/'summary.json',summary)
    print('PANEL',json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collect')
    c.add_argument('--teacher',type=Path,default=DEFAULT_TEACHER)
    c.add_argument('--positions',type=int,default=5000,help='Total including validation/test')
    c.add_argument('--validation',type=int,default=500);c.add_argument('--test',type=int,default=500)
    c.add_argument('--cap',type=int,default=200);c.add_argument('--depth',type=int,default=7)
    c.add_argument('--roots',type=int,default=4);c.add_argument('--wide-roots',type=int,default=8)
    c.add_argument('--wide-fraction',type=float,default=.2);c.add_argument('--teacher-fraction',type=float,default=.75)
    c.add_argument('--scenarios',type=int,default=2);c.add_argument('--simulations',type=int,default=4)
    c.add_argument('--inference-batch',type=int,default=256);c.add_argument('--seed',type=int,default=9262200)
    c.add_argument('--resume',action='store_true')
    t=sub.add_parser('train');t.add_argument('--bank',type=Path,required=True)
    t.add_argument('--teacher',type=Path);t.add_argument('--updates',type=int,default=2000)
    t.add_argument('--batch',type=int,default=8);t.add_argument('--rate',type=float,default=3e-6)
    t.add_argument('--gap',type=float,default=.05);t.add_argument('--margin',type=float,default=.05)
    t.add_argument('--temperature',type=float,default=.15);t.add_argument('--report-every',type=int,default=250)
    t.add_argument('--seed',type=int,default=9562200)
    e=sub.add_parser('panel');e.add_argument('--model',type=Path,required=True)
    e.add_argument('--episodes',type=int,default=1);e.add_argument('--cap',type=int,default=300)
    e.add_argument('--seed',type=int,default=9662200)
    for q in (c,t,e):
        q.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        q.add_argument('--threads',type=int,default=1);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.threads<1:p.error('Positive thread count required')
    if a.command=='collect':
        if (min(a.validation,a.test,a.cap,a.depth,a.roots,a.wide_roots,a.scenarios,a.simulations,a.inference_batch)<1
            or a.positions<=a.validation+a.test or a.depth>14 or a.wide_roots<a.roots
            or not 0<=a.wide_fraction<=1 or not 0<=a.teacher_fraction<=1):p.error('Invalid collection budget')
    elif a.command=='train':
        if (min(a.updates,a.batch,a.report_every)<1 or not 0<a.rate<=3e-6
                or not all(math.isfinite(x) and x>0 for x in (a.gap,a.margin,a.temperature))):p.error('Invalid training settings')
    elif min(a.episodes,a.cap)<1:p.error('Invalid panel budget')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    random.seed(a.seed);np.random.seed(a.seed%(2**32))
    {'collect':collect,'train':train,'panel':panel}[a.command](a)


if __name__=='__main__':main()
