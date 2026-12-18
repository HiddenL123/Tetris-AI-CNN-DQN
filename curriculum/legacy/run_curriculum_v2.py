"""Placement-budget tactical curriculum V2; uses immutable Benchmark V1."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import json
import random
from collections import OrderedDict
from pathlib import Path

PANEL = ('s1_round_20000','s1_round_5000','s1_round_10000',
         'pilot_primary_10k_residual','combined_prune25_55k_20261208',
         'pilot_primary_10k_classic','dqn_seed2_140k','heuristic_balanced_v1')
TRAIN_POOL = ('s1_round_20000','s1_round_5000','pilot_primary_10k_residual',
              'ranked_primary10k','s5_round_10000','dqn_seed2_160k')
MIX = {'control':(0.,0.), 'balanced':(.30,.20), 'intensive':(.45,.30)}


def write(path, data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)


def read_panel(path):
    from tetris_ai import rating
    path=path.resolve()
    m=json.loads((path/'manifest.json').read_text())
    if (m['protocol'],m['anchor'],m['cap'],m['profiles'])!=(rating.PROTOCOL,1000,rating.CAP,list(rating.PROFILES)):
        raise ValueError('Benchmark protocol mismatch')
    entries={e['name']:dict(e) for e in m['entries']}
    for e in entries.values():
        if e['kind']=='cnn':
            e['path']=str(path/e['path'])
            if rating.digest(e['path'])!=e['id']: raise ValueError('Frozen weights changed: '+e['name'])
    return m,entries


def grid_for(board, family, x, side, level):
    grid=[[0]*10 for _ in range(board.BOARD_HEIGHT)]
    if family=='tetris':
        for row in grid[-4:]: row[:]=[int(c!=x) for c in range(10)]
        if level==2:
            # Remove a 2x2 patch adjacent to the well, to be filled by O.
            for y in (-4,-3):
                for c in (x+side,x+2*side): grid[y][c]=0
    else:
        grid[-1]=[int(c!=x) for c in range(10)]
        grid[-2]=[int(abs(c-x)>1) for c in range(10)]
        if level==1:
            for c in (x+side,x+2*side,x+3*side): grid[-3][c]=1
            grid[-4][x+3*side]=1
    return grid


def successes(board,family):
    lines=4 if family=='tetris' else 2
    for action,(state,seq) in board.get_next_states().items():
        if int(state[1][8])!=lines: continue
        trial=copy.deepcopy(board)
        trial.play_moves(action,mode='realistic',move_seq=seq)
        if not trial.game_over and trial.last_lines==lines and (family=='tetris' or trial.last_spin=='T Full'):
            return True
    return False


def prepared(env,rng,family,level):
    """Generate a synthetic occupancy with a legal 1/2-placement solution.
    Keep the actual bag, queue and RNG together by constructing a real board.
    Never expose the certifying solution to the agent.
    """
    from tetris_ai.multiplayer import VersusBoard
    for _ in range(240):
        b=VersusBoard(env.player.rules,seed=rng.getrandbits(64),
                      recovery_weight=env.recovery_weight,observation_version=env.observation_version)
        target=0 if family=='tetris' else 1
        if level==1 and b.current_piece!=target: continue
        if level==2 and (b.current_piece not in ((6,) if family=='tetris' else (2,3)) or b.queue[0]!=target): continue
        x=rng.randrange(3,7); side=rng.choice((-1,1))
        b.board=grid_for(b,family,x,side,level)
        if not b.is_valid_position(b._get_rotated_piece(b.current_rotation),b.current_pos): continue
        if level==1:
            valid=successes(b,family)
        else:
            valid=False
            # Legal non-hold preparation followed by a certified attack.
            for action,(state,seq) in b.get_next_states().items():
                if action[2] or int(state[1][8])!=0: continue
                trial=copy.deepcopy(b)
                trial.play_moves(action,mode='realistic',move_seq=seq)
                if trial.game_over: continue
                if family=='tetris' and trial.board!=grid_for(trial,family,x,side,1): continue
                if successes(trial,family): valid=True; break
        if valid:
            env.player=b; env._context(); return True
    return False


def choose_category(branch, placements):
    """At reset, serve the largest placement deficit; never sample zero-share groups."""
    off, defense = MIX[branch]
    targets = {'ordinary': 1-off-defense, 'offensive': off, 'downstack': defense}
    actual = {k: 0 for k in targets}
    for key, n in placements.items():
        category = 'offensive' if key.startswith(('tetris_', 'tsd_')) else key.split('_')[0]
        actual[category] += n
    total = sum(actual.values())
    return max((k for k in targets if targets[k]>0),
               key=lambda k: targets[k]*(total+1)-actual[k])


def choose_tactic(placements, unlocked):
    # Balance total offensive placements across families and unlocked levels.
    def exposure(f):
        return sum(n for k,n in placements.items() if k.startswith(f+'_'))
    family = min(('tetris','tsd'), key=exposure)
    levels = (1,2) if unlocked.get(family,False) else (1,)
    level = min(levels,key=lambda l:placements.get(f'{family}_L{l}',0))
    return family,level


def recovery_start(env,rng):
    lines=rng.randint(2,4)
    for b in (env.player,env.enemy):
        b.enqueue(lines); b.clock=b.rules.delay; b.resolve_garbage(env.rng)
        b.clock=0.; b.received=b.last_received=0
    env.recovery_start=True; env.initial_garbage=lines
    env._context()


def load_cached(entry,device,cache):
    import torch
    from evaluation.run_ladder import load_policy
    name=entry['name']
    if name not in cache:
        if len(cache)>=2: cache.popitem(last=False)
        # A cache miss (including after resume) must not consume learner RNG.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device=='cuda' else []):
            cache[name]=load_policy(entry,device)
    cache.move_to_end(name)
    return cache[name]


def setup_episode(env,rng,branch,placements,unlocked,pool,device,cache):
    category=choose_category(branch,placements)
    env.recovery_probability=0.
    env.reset()
    kind='ordinary'; level=0
    if category=='offensive':
        kind,level=choose_tactic(placements,unlocked)
        if not prepared(env,rng,kind,level):
            raise RuntimeError(f'Could not certify {kind} level {level}; no silent fallback')
    elif category=='downstack':
        recovery_start(env,rng); kind='downstack'
    opponent_entry=rng.choice(pool) if rng.random()<.75 else None
    opponent=load_cached(opponent_entry,device,cache) if opponent_entry else None
    if opponent is not None: env.enemy_pps=env.player_pps
    env.set_opponent_model(opponent)
    return kind,level,opponent_entry,opponent


def horizon(kind,level):
    return {'ordinary':1000,'downstack':15}.get(kind,5 if level==1 else 8)


def hit(board,kind):
    return ((kind=='tetris' and board.last_lines==4) or
            (kind=='tsd' and board.last_lines==2 and board.last_spin=='T Full'))


def should_truncate(kind,level,pieces,done):
    return not done and kind!='ordinary' and pieces>=horizon(kind,level)


def store_transition(agent,env,obs,reward,done):
    # A tactical reset must not replace this successor with the next episode's board.
    following={} if done else env.get_next_states()
    agent.add_to_memory(obs,[v[0] for v in following.values()],reward,done)
    return following


def tactical_tests(model,device,profiles,seed,examples):
    """Fixed held-out synthetic positions; greedy, no replay, no training state changes."""
    import numpy as np
    import torch
    from tetris_ai.multiplayer import BattleMatch
    rng=random.Random(seed)
    stats={}; records=[]; recovery=[]
    from tetris_ai.learning import board_health
    old=model.training; model.eval()
    try:
        with torch.inference_mode():
            for profile in profiles:
                for family in ('tetris','tsd'):
                    for level in (1,2):
                        key=f'{family}_L{level}'
                        counts=stats.setdefault(key,[0,0])
                        for example in range(examples):
                            env=BattleMatch(profile,'balanced',rng.getrandbits(64),1000,
                                player_pps=1.,recovery_weight=model.recovery_weight,
                                observation_version=model.observation_version)
                            if not prepared(env,rng,family,level):
                                raise RuntimeError(f'Cannot certify diagnostic {profile}/{key}')
                            success=False
                            for _ in range(level):
                                items=list(env.get_next_states().items())
                                if not items: break
                                idx=int(np.argmax(model.batch_predict([v[0] for _,v in items],device)))
                                action,(_,seq)=items[idx]
                                _,done=env.step(action,seq,mode='realistic')
                                success |= hit(env.player,family)
                                if done or success: break
                            counts[0]+=int(success); counts[1]+=1
                            records.append(dict(profile=profile,skill=key,example=example,success=bool(success)))
                # Recovery probes use the same 15-placement horizon as training,
                # but independent seeds and no exploration or learning.
                for example in range(examples):
                    env=BattleMatch(profile,'balanced',rng.getrandbits(64),1000,
                        player_pps=1.,recovery_weight=model.recovery_weight,
                        observation_version=model.observation_version)
                    recovery_start(env,rng)
                    start=board_health(env.player.board[env.player.hidden_rows:])['holes']
                    for _ in range(horizon('downstack',0)):
                        items=list(env.get_next_states().items())
                        if not items: break
                        idx=int(np.argmax(model.batch_predict([v[0] for _,v in items],device)))
                        action,(_,seq)=items[idx]
                        _,done=env.step(action,seq,mode='realistic')
                        if done: break
                    end=board_health(env.player.board[env.player.hidden_rows:])['holes']
                    r=dict(profile=profile,skill='downstack_L0',example=example,
                           survived=not env.player.game_over,lines=env.player.lines_cleared,
                           hole_change=end-start,initial_garbage=env.initial_garbage,
                           pieces=env.pieces,outcome=env.outcome)
                    recovery.append(r); records.append(r)
    finally: model.train(old)
    scores={k:w/n for k,(w,n) in stats.items()}
    if recovery:
        for key in ('survived','lines','hole_change'):
            scores['downstack_'+key]=sum(r[key] for r in recovery)/len(recovery)
    return scores,records


def update_mastery(state, scores, threshold=.8):
    # Monotone unlock; retain level 1 practice after level 2 opens.
    for family in ('tetris','tsd'):
        if scores.get(family+'_L1',0)>=threshold:
            state['unlocked'][family]=True


def evaluate(model,m,entries,device,seed,seeds):
    from evaluation.run_ladder import load_policy,play
    from tetris_ai.frozen_elo import estimate
    results=[]; counts=[]; sent=generated=pieces=0; holes=[]
    old=model.training; model.eval()
    try:
        for name in m['panel']:
            e=entries[name]; other=load_policy(e,device)
            w=l=c=d=0
            for profile in m['profiles']:
                for s in range(seed,seed+seeds):
                    for swap in (False,True):
                        outcome,detail=play(other if swap else model,model if swap else other,profile,s)
                        if swap and outcome in ('win','loss'): outcome={'win':'loss','loss':'win'}[outcome]
                        own=detail['second' if swap else 'first']
                        w+=outcome=='win'; l+=outcome=='loss'; c+=outcome=='capped'; d+=outcome=='draw'
                        sent+=own['sent']; generated+=own['generated']; pieces+=own['pieces']; holes.append(own['peak_holes'])
                        results.append(dict(opponent=name,profile=profile,seed=s,swap=swap,outcome=outcome,details=own))
            counts.append((e['elo'],w,l)); del other
            print('benchmark',name,w,l,c,d,flush=True)
    finally: model.train(old)
    elo,se=estimate(counts)
    return dict(frozen_elo=elo,elo_se=se,generated_app=generated/max(1,pieces),sent_app=sent/max(1,pieces),
                cap_rate=sum(r['outcome']=='capped' for r in results)/len(results),peak_holes=sum(holes)/len(holes),
                wins=sum(r['outcome']=='win' for r in results),losses=sum(r['outcome']=='loss' for r in results)),results


def train(args):
    import numpy as np
    import torch
    from tetris_ai import native_search,rating
    from tetris_ai.ddqn_agent import DDQNAgent
    from tetris_ai.model import build_model,checkpoint_model_config
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai.logs import CustomTensorBoard
    from rl.run_train import save_weights,save_checkpoint
    m,entries=read_panel(args.benchmark)
    source=entries[PANEL[0]]['path']; pool=[entries[n] for n in m['training_pool']]
    out=args.output.resolve(); manifest_hash=rating.digest(args.benchmark/'manifest.json')
    config=dict(curriculum_version=2,tactical_examples=args.tactical_examples,tactical_seed=args.tactical_seed,branch=args.branch,seed=args.seed,rate=args.rate,benchmark=str(args.benchmark.resolve()),manifest_hash=manifest_hash,
                eval_seed=args.eval_seed,eval_seeds=args.eval_seeds,eval_every=args.eval_every,memory=args.memory,warmup=args.warmup,
                device=args.device,backend=args.backend,threads=args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(args.threads)
    native_search.set_backend(args.backend)
    rng=random.Random(args.seed+1)
    p=torch.load(source,map_location='cpu',weights_only=True)
    agent=DDQNAgent(model=build_model(p['format_version'],p['architecture'],checkpoint_model_config(p)),device=args.device,
        mem_size=args.memory,replay_start_size=args.warmup,discount=.99,update_target_every=1000,
        candidate_batch_size=256,epsilon_val=[(0,.05),(100000000,.05)])
    agent.model.load_state_dict(p['state_dict']); agent.target_model.load_state_dict(p['state_dict'])
    agent.model.recovery_weight=p['recovery_weight']
    for g in agent.model.optimizer.param_groups:g['lr']=args.rate
    env=BattleMatch('mixed','mixed',args.seed,1000,player_pps=1.,recovery_weight=p['recovery_weight'],observation_version=p['format_version'])
    ck=out/'checkpoint_latest.pt'
    cache=OrderedDict()
    if args.resume:
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        if saved['config']!=config:raise ValueError('Resume configuration differs')
        agent.model.load_state_dict(saved['online']); agent.target_model.load_state_dict(saved['target'])
        agent.model.optimizer.load_state_dict(saved['optimizer']); agent.memory.load_state_dict(saved['replay'])
        agent.step=saved['step']; agent._step_epsilon(); env=saved['env']; candidates=saved['candidates']; state=saved['training_state']
        rng.setstate(state['rng']); e=entries[state['opponent']] if state['opponent'] else None
        opponent=load_cached(e,args.device,cache) if e else None
        env.set_opponent_model(opponent)
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
        if args.device=='cuda' and saved['cuda_rng'] is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
    else:
        if out.exists():raise FileExistsError(out)
        out.mkdir(parents=True); write(out/'config.json',config)
        kind,level,e,opponent=setup_episode(env,rng,args.branch,{}, {},pool,args.device,cache)
        state=dict(kind=kind,level=level,opponent=e['name'] if e else None,counts={},placements={},success={},episode_success=False,last_eval=-1,best=None,unlocked={'tetris':False,'tsd':False},truncations={},natural_ends={})
        candidates=env.get_next_states()
    log=CustomTensorBoard(str(out/'charts'))
    def status():
        write(out/'curriculum_status.json',dict(step=agent.step,episodes=state['counts'],placements=state['placements'],success=state['success'],truncations=state['truncations'],natural_ends=state['natural_ends'],unlocked=state['unlocked']))
    def save():
        status()
        state['rng']=rng.getstate()
        save_checkpoint(ck,agent,env,candidates,config,training_state=state)
        save_weights(out/f'model_step{agent.step}.pth',agent.model)
    def benchmark():
        if not args.eval_seeds and not args.tactical_examples:
            state['last_eval']=agent.step; return
        # Restore RNGs and model training mode; evaluation never changes training env.
        py=random.getstate(); nr=np.random.get_state()
        try:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if args.device=='cuda' else []):
                metrics,games=evaluate(agent.model,m,entries,args.device,args.eval_seed,args.eval_seeds) if args.eval_seeds else ({'frozen_elo':None},[])
                scores, puzzles=tactical_tests(agent.model,args.device,m['profiles'],args.tactical_seed,args.tactical_examples) if args.tactical_examples else ({},[])
        finally:random.setstate(py); np.random.set_state(nr)
        if state.get('baseline') is None:state['baseline']=metrics['frozen_elo']
        if metrics['frozen_elo'] is not None and state['baseline'] is not None:metrics['elo_gain']=metrics['frozen_elo']-state['baseline']
        update_mastery(state,scores)
        write(out/f'validation_{agent.step}.json',dict(step=agent.step,metrics=metrics,games=games,tactical_scores=scores,tactical_games=puzzles,unlocked=state['unlocked']))
        log.log(agent.step,{'tactical_test':scores,'unlocked':{k:int(v) for k,v in state['unlocked'].items()}})
        print('TACTICAL',agent.step,scores,'unlocked',state['unlocked'],flush=True)
        log.log(agent.step,{'eval':metrics}); log.writer.flush()
        if metrics['frozen_elo'] is not None and (state['best'] is None or metrics['frozen_elo']>state['best']):
            state['best']=metrics['frozen_elo'];save_weights(out/'model_best.pth',agent.model)
        state['last_eval']=agent.step; print('EVAL',agent.step,metrics,flush=True)
    try:
        if state['last_eval']<0:save();benchmark();save()
        while agent.step<args.steps:
            items=list(candidates.items())
            if not items:raise RuntimeError('No candidate placements')
            idx=random.randrange(len(items)) if random.random()<agent.epsilon else int(np.argmax(agent.model.batch_predict([v[0] for _,v in items],args.device)))
            action,(obs,seq)=items[idx]
            reward,done=env.step(action,seq,opponent_model=opponent)
            # Time-limit truncation is NOT a terminal environment transition.
            # Retain the real successor before reset and keep bootstrap enabled.
            kind=state['kind']; key=f'{kind}_L{state["level"]}'
            state['placements'][key]=state['placements'].get(key,0)+1
            if env.pieces<=state['level'] and hit(env.player,kind):state['episode_success']=True
            truncated=should_truncate(kind,state['level'],env.pieces,done)
            following=store_transition(agent,env,obs,reward,done)
            if agent.step%4==0 and len(agent.memory)>=max(args.warmup,32):agent.train(32)
            agent.increment_step()
            if done or truncated:
                endings=state['truncations'] if truncated else state['natural_ends']
                endings[key]=endings.get(key,0)+1
                state['counts'][key]=state['counts'].get(key,0)+1
                state['success'][key]=state['success'].get(key,0)+int(state['episode_success'])
                del opponent
                kind,level,e,opponent=setup_episode(env,rng,args.branch,state['placements'],state['unlocked'],pool,args.device,cache)
                state.update(kind=kind,level=level,opponent=e['name'] if e else None,episode_success=False)
                following=env.get_next_states()
            candidates=following
            if agent.step%1000==0:
                log.log(agent.step,{'curriculum':{k:state['success'][k]/v for k,v in state['counts'].items() if k.startswith(('tsd','tetris'))},'placements':state['placements']})
                status()
                print('step',agent.step,'episodes',state['counts'],'placements',state['placements'],flush=True)
            if agent.step%args.eval_every==0:save();benchmark();save()
        if state['last_eval']!=agent.step:benchmark()
        save(); save_weights(out/'model_final.pth',agent.model)
    finally:log.close()


def audit(args):
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    native_search.set_backend(args.backend)
    torch.set_num_threads(args.threads)
    m,entries=read_panel(args.benchmark)
    model=load_multiplayer_weights(args.weights,args.device).eval().requires_grad_(False)
    metrics,games=evaluate(model,m,entries,args.device,args.eval_seed,args.eval_seeds)
    scores,puzzles=tactical_tests(model,args.device,m['profiles'],args.tactical_seed,args.tactical_examples)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists(): raise FileExistsError(args.output)
    write(args.output,dict(metrics=metrics,games=games,tactical_scores=scores,tactical_games=puzzles,
                           eval_seed=args.eval_seed,eval_seeds=args.eval_seeds,tactical_seed=args.tactical_seed,
                           weights=str(args.weights.resolve())))
    print('AUDIT',metrics,scores,flush=True)


def preflight(args):
    from tetris_ai import native_search
    from tetris_ai.multiplayer import BattleMatch
    native_search.set_backend(args.backend)
    rng=random.Random(47201)
    for profile in ('balanced','combo','pressure'):
        env=BattleMatch(profile,'balanced',47201)
        for family in ('tetris','tsd'):
            for level in (1,2):
                for _ in range(args.examples):
                    env.reset()
                    if not prepared(env,rng,family,level):
                        raise RuntimeError(f'No certified example: {profile}/{family}/{level}')
                print('PASS',profile,family,level,args.examples,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('preflight');q.add_argument('--backend',choices=('auto','native','python'),default='native');q.add_argument('--examples',type=int,default=2)
    t=sub.add_parser('train');t.add_argument('--benchmark',type=Path,default=Path('benchmarks/v1'));t.add_argument('--output',type=Path,required=True)
    t.add_argument('--branch',choices=MIX,default='balanced');t.add_argument('--steps',type=int,default=20000);t.add_argument('--seed',type=int,default=42026)
    t.add_argument('--rate',type=float,default=3e-6);t.add_argument('--device',choices=('cpu','cuda'),default='cuda');t.add_argument('--threads',type=int,default=4)
    t.add_argument('--backend',choices=('auto','native','python'),default='native');t.add_argument('--memory',type=int,default=10000);t.add_argument('--warmup',type=int,default=2000)
    t.add_argument('--tactical-examples',type=int,default=3,help='Diagnostic examples per skill/profile; 0 disables mastery unlocking');t.add_argument('--tactical-seed',type=int,default=161000)
    t.add_argument('--eval-every',type=int,default=5000);t.add_argument('--eval-seed',type=int,default=151000);t.add_argument('--eval-seeds',type=int,default=1);t.add_argument('--resume',action='store_true')
    v=sub.add_parser('audit');v.add_argument('--weights',type=Path,required=True);v.add_argument('--output',type=Path,required=True);v.add_argument('--benchmark',type=Path,default=Path('benchmarks/v1'))
    v.add_argument('--device',choices=('cpu','cuda'),default='cuda');v.add_argument('--backend',choices=('auto','native','python'),default='native');v.add_argument('--threads',type=int,default=4)
    v.add_argument('--eval-seed',type=int,default=152000);v.add_argument('--eval-seeds',type=int,default=3);v.add_argument('--tactical-seed',type=int,default=162000);v.add_argument('--tactical-examples',type=int,default=5)
    a=p.parse_args()
    if a.command=='preflight':
        if a.examples<1:p.error('Positive example count required')
        preflight(a)
    elif a.command=='audit':
        if min(a.eval_seeds,a.tactical_examples,a.threads)<1:p.error('Positive audit counts required')
        audit(a)
    else:
        if min(a.steps,a.threads,a.warmup,a.eval_every)<=0 or a.memory<max(a.warmup,32) or min(a.eval_seeds,a.tactical_examples)<0 or not 0<a.rate<1:p.error('Invalid training settings')
        train(a)

if __name__=='__main__':main()
