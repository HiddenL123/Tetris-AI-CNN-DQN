"""Demonstration-assisted tactical curriculum V3; uses immutable Benchmark V1."""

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
MIX = {'control':(0.,0.), 'balanced':(.25,.10), 'intensive':(.40,.10)}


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
    # Practice construction preferentially, retain a smaller execution allocation.
    weights={'tetris_L1':.10,'tetris_L2':.30,'tsd_L1':.15,'tsd_L2':.45}
    total=sum(placements.get(k,0) for k in weights)
    key=max(weights,key=lambda k:weights[k]*(total+1)-placements.get(k,0))
    family,level=key.split('_L')
    return family,int(level)


def demonstration(board, family, remaining):
    """Return a legal action certified by simulation, never a fabricated Q target."""
    for action,(obs,seq) in board.get_next_states().items():
        if remaining==1 and int(obs[1][8])!=(4 if family=='tetris' else 2):continue
        if remaining==2 and (action[2] or int(obs[1][8])!=0):continue
        trial=copy.deepcopy(board)
        trial.play_moves(action,mode='realistic',move_seq=seq)
        if trial.game_over:continue
        if hit(trial,family) or (remaining==2 and successes(trial,family)):
            return action
    return None


def protected_add(buffer, example, capacity):
    buffer.append(example)
    if len(buffer)>capacity:del buffer[0]


def auxiliary_update(agent, demos, anchors, rng, demo_weight, anchor_weight):
    """Small ranking loss on verified actions; preserve original relative Q values on ordinary boards."""
    import torch
    import torch.nn.functional as F
    model=agent.model; model.train()
    loss=None; dl=al=None
    if demos and demo_weight:
        states,index=rng.choice(demos)
        q=model(*agent.tensors(states)).flatten()
        mask=torch.arange(len(states),device=q.device)!=index
        if mask.any():
            dl=F.relu(.10+q[mask]-q[index]).mean()
            loss=demo_weight*dl
    if anchors and anchor_weight:
        states,target=rng.choice(anchors)
        q=model(*agent.tensors(states)).flatten()
        t=torch.as_tensor(target,device=q.device,dtype=q.dtype)
        al=F.smooth_l1_loss(q-q.mean(),t-t.mean())
        loss=anchor_weight*al if loss is None else loss+anchor_weight*al
    if loss is not None:
        model.optimizer.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        model.optimizer.step()
    return (None if dl is None else dl.item(),None if al is None else al.item())


def eligible(metrics,scores,baseline,baseline_scores,elo_floor):
    if metrics.get('frozen_elo') is None or baseline is None or not all(k in scores and k in baseline_scores for k in ('tetris_L1','tetris_L2','tsd_L1','tsd_L2')):return False
    return (metrics['frozen_elo']>=baseline-elo_floor and
            scores.get('tetris_L1',0)>=baseline_scores.get('tetris_L1',0)-.10 and
            scores.get('tsd_L1',0)>=baseline_scores.get('tsd_L1',0)-.10 and
            all(scores.get(k,0)>=baseline_scores.get(k,0)-.10 for k in ('tetris_L2','tsd_L2')))


def capability(scores):
    return (scores.get('tsd_L2',0)+scores.get('tetris_L2',0))/2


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
    config=dict(curriculum_version=3,demo_probability=args.demo_probability,demo_weight=args.demo_weight,anchor_weight=args.anchor_weight,elo_floor=args.elo_floor,tactical_examples=args.tactical_examples,tactical_seed=args.tactical_seed,branch=args.branch,seed=args.seed,rate=args.rate,benchmark=str(args.benchmark.resolve()),manifest_hash=manifest_hash,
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
    teacher=build_model(p['format_version'],p['architecture'],checkpoint_model_config(p)).to(args.device).eval().requires_grad_(False)
    teacher.load_state_dict(p['state_dict']); teacher.recovery_weight=p['recovery_weight']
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
        state=dict(kind=kind,level=level,opponent=e['name'] if e else None,counts={},placements={},success={},episode_success=False,last_eval=-1,best=None,unlocked={'tetris':False,'tsd':False},truncations={},natural_ends={},demos=[],anchors=[],guided=0,certified=0,attempted=0,baseline_scores={},best_key=None,demo_by_skill={},assisted=False,autonomous_counts={},autonomous_success={})
        candidates=env.get_next_states()
    log=CustomTensorBoard(str(out/'charts'))
    def status():
        write(out/'curriculum_status.json',dict(step=agent.step,episodes=state['counts'],placements=state['placements'],success=state['success'],truncations=state['truncations'],natural_ends=state['natural_ends'],unlocked=state['unlocked'],guided=state['guided'],certified=state['certified'],attempted=state['attempted'],protected_demos=len(state['demos']),protected_anchors=len(state['anchors']),demo_by_skill=state['demo_by_skill'],autonomous_counts=state['autonomous_counts'],autonomous_success=state['autonomous_success']))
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
        if state.get('baseline') is None:state['baseline']=metrics['frozen_elo'];state['baseline_scores']=scores.copy()
        if metrics['frozen_elo'] is not None and state['baseline'] is not None:metrics['elo_gain']=metrics['frozen_elo']-state['baseline']
        update_mastery(state,scores)
        write(out/f'validation_{agent.step}.json',dict(step=agent.step,metrics=metrics,games=games,tactical_scores=scores,tactical_games=puzzles,unlocked=state['unlocked']))
        log.log(agent.step,{'tactical_test':scores,'unlocked':{k:int(v) for k,v in state['unlocked'].items()}})
        print('TACTICAL',agent.step,scores,'L1_threshold_ever_met',state['unlocked'],flush=True)
        log.log(agent.step,{'eval':metrics}); log.writer.flush()
        accepted=eligible(metrics,scores,state['baseline'],state['baseline_scores'],args.elo_floor)
        key=(capability(scores),metrics['frozen_elo']) if accepted else None
        if key is not None and (state['best_key'] is None or key>tuple(state['best_key'])):
            state['best_key']=key;state['best']=metrics['frozen_elo']
            save_weights(out/'model_best.pth',agent.model)
            write(out/'selected.json',dict(step=agent.step,metrics=metrics,tactical_scores=scores,elo_floor=args.elo_floor))
        print('RETENTION',agent.step,'eligible',accepted,'construction',capability(scores),flush=True)
        state['last_eval']=agent.step; print('EVAL',agent.step,metrics,flush=True)
    try:
        if state['last_eval']<0:save();benchmark();save()
        while agent.step<args.steps:
            items=list(candidates.items())
            if not items:raise RuntimeError('No candidate placements')
            kind=state['kind']; remaining=state['level']-env.pieces
            idx=random.randrange(len(items)) if random.random()<agent.epsilon else int(np.argmax(agent.model.batch_predict([v[0] for _,v in items],args.device)))
            states=[v[0] for _,v in items]
            if args.branch!='control' and kind in ('tetris','tsd') and remaining>0:
                state['attempted']+=1
                stats=state['demo_by_skill'].setdefault(f'{kind}_L{state["level"]}',dict(attempted=0,certified=0,guided=0))
                stats['attempted']+=1
                # Re-certify at every step because live garbage may invalidate a plan.
                action_demo=demonstration(env.player,kind,remaining)
                if action_demo is not None:
                    di=next((i for i,(a,_) in enumerate(items) if a==action_demo),None)
                    if di is not None:
                        state['certified']+=1;stats['certified']+=1
                        protected_add(state['demos'],(states,di),512)
                        if rng.random()<args.demo_probability:
                            idx=di;state['guided']+=1;stats['guided']+=1;state['assisted']=True
            if args.branch!='control' and kind=='ordinary' and agent.step%20==0:
                with torch.inference_mode():
                    target=list(map(float,teacher.batch_predict(states,args.device)))
                protected_add(state['anchors'],(states,target),256)
            action,(obs,seq)=items[idx]
            reward,done=env.step(action,seq,opponent_model=opponent)
            # Time-limit truncation is NOT a terminal environment transition.
            # Retain the real successor before reset and keep bootstrap enabled.
            kind=state['kind']; key=f'{kind}_L{state["level"]}'
            state['placements'][key]=state['placements'].get(key,0)+1
            if env.pieces<=state['level'] and hit(env.player,kind):state['episode_success']=True
            truncated=should_truncate(kind,state['level'],env.pieces,done)
            following=store_transition(agent,env,obs,reward,done)
            if agent.step%4==0 and len(agent.memory)>=max(args.warmup,32):
                agent.train(32)
                if args.branch!='control' and agent.step%16==0:
                    dl,al=auxiliary_update(agent,state['demos'],state['anchors'],rng,args.demo_weight,args.anchor_weight)
                    log.log(agent.step,{'auxiliary':{'demo_margin':dl,'anchor_loss':al}})
            agent.increment_step()
            if done or truncated:
                endings=state['truncations'] if truncated else state['natural_ends']
                endings[key]=endings.get(key,0)+1
                state['counts'][key]=state['counts'].get(key,0)+1
                state['success'][key]=state['success'].get(key,0)+int(state['episode_success'])
                if kind in ('tetris','tsd') and not state['assisted']:
                    state['autonomous_counts'][key]=state['autonomous_counts'].get(key,0)+1
                    state['autonomous_success'][key]=state['autonomous_success'].get(key,0)+int(state['episode_success'])
                del opponent
                kind,level,e,opponent=setup_episode(env,rng,args.branch,state['placements'],state['unlocked'],pool,args.device,cache)
                state.update(kind=kind,level=level,opponent=e['name'] if e else None,episode_success=False,assisted=False)
                following=env.get_next_states()
            candidates=following
            if agent.step%1000==0:
                log.log(agent.step,{'curriculum':{k:state['success'][k]/v for k,v in state['counts'].items() if k.startswith(('tsd','tetris'))},'placements':state['placements'],'autonomous_curriculum':{k:state['autonomous_success'][k]/v for k,v in state['autonomous_counts'].items()},'demonstrations':{'guided':state['guided'],'certified':state['certified'],'attempted':state['attempted'],'buffer':len(state['demos'])}})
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
    t.add_argument('--rate',type=float,default=1e-6);t.add_argument('--device',choices=('cpu','cuda'),default='cuda');t.add_argument('--threads',type=int,default=4)
    t.add_argument('--backend',choices=('auto','native','python'),default='native');t.add_argument('--memory',type=int,default=10000);t.add_argument('--warmup',type=int,default=2000)
    t.add_argument('--tactical-examples',type=int,default=10,help='Diagnostic examples per skill/profile; 0 disables tactical tests (smoke only)');t.add_argument('--tactical-seed',type=int,default=161000)
    t.add_argument('--eval-every',type=int,default=5000);t.add_argument('--eval-seed',type=int,default=151000);t.add_argument('--eval-seeds',type=int,default=2);t.add_argument('--resume',action='store_true')
    t.add_argument('--demo-probability',type=float,default=.5);t.add_argument('--demo-weight',type=float,default=.1);t.add_argument('--anchor-weight',type=float,default=.5);t.add_argument('--elo-floor',type=float,default=40.)
    v=sub.add_parser('audit');v.add_argument('--weights',type=Path,required=True);v.add_argument('--output',type=Path,required=True);v.add_argument('--benchmark',type=Path,default=Path('benchmarks/v1'))
    v.add_argument('--device',choices=('cpu','cuda'),default='cuda');v.add_argument('--backend',choices=('auto','native','python'),default='native');v.add_argument('--threads',type=int,default=4)
    v.add_argument('--eval-seed',type=int,default=152000);v.add_argument('--eval-seeds',type=int,default=5);v.add_argument('--tactical-seed',type=int,default=162000);v.add_argument('--tactical-examples',type=int,default=20)
    a=p.parse_args()
    if a.command=='preflight':
        if a.examples<1:p.error('Positive example count required')
        preflight(a)
    elif a.command=='audit':
        if min(a.eval_seeds,a.tactical_examples,a.threads)<1:p.error('Positive audit counts required')
        audit(a)
    else:
        if min(a.steps,a.threads,a.warmup,a.eval_every)<=0 or a.memory<max(a.warmup,32) or min(a.eval_seeds,a.tactical_examples)<0 or not 0<a.rate<1:p.error('Invalid training settings')
        if not 0<=a.demo_probability<=1 or not all(__import__('math').isfinite(x) and x>=0 for x in (a.demo_weight,a.anchor_weight,a.elo_floor)):p.error('Invalid V3 settings')
        train(a)

if __name__=='__main__':main()
