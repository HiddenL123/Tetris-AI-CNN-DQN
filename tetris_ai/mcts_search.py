"""Sampled seven-bag PUCT: own-board, no new opponent actions.

Fixed-horizon neural rollouts; equal search allocations per root/scenario.
Private bag order is never used. Scenario-conditioned future moves are
optimistic, as in bag_search; only the executed root move is shared.
"""
import copy
import math
import random
import time
from dataclasses import dataclass, field
from collections import OrderedDict

import numpy as np

from .bag_search import blind_states, sampled_board
from . import native_search
from .multiplayer import VersusBoard

GAMMA=.99


def widening(visits,count,k=2.,alpha=.5):
    return min(count,max(1,math.ceil(k*(visits+1)**alpha)))


def priors(q,temperature):
    q=np.asarray(q,dtype=float)
    p=np.exp(np.clip((q-q.max())/temperature,-60.,0.))
    return p/p.sum()


@dataclass
class Edge:
    node: object
    reward: float
    visits: int=0
    total: float=0.


@dataclass
class Node:
    board: object
    rng_state: object
    entries: object=None
    q: object=None
    prior: object=None
    order: object=None
    potential: float=0.
    visits: int=0
    children: dict=field(default_factory=dict)


class Deadline(Exception):
    pass


class Search:
    def __init__(self,model,device,temperature,exploration,k,alpha,deadline,batch_size=0,cache=None,guard=None,allow_soft_drop=True):
        self.model=model;self.device=device;self.temperature=temperature
        self.exploration=exploration;self.k=k;self.alpha=alpha;self.deadline=deadline
        self.expanded=0;self.predictions=0
        self.fast=native_search.fast_engine()
        self.precision=native_search.mcts_precision()
        if self.precision=='fp16' and str(device).split(':')[0]!='cuda':
            raise ValueError('FP16 MCTS inference requires a CUDA device')
        self.batch_size=batch_size;self.cache=cache;self.guard=guard;self.allow_soft_drop=allow_soft_drop
        self.timings=dict(candidate_ms=0.,inference_ms=0.,simulation_ms=0.,cache_hits=0,evaluated_candidates=0,
                          cache_ms=0.,pathless_candidates=0,root_duplicates=0)

    def check(self):
        if self.guard is not None:self.guard()
        if self.deadline is not None and time.perf_counter()>=self.deadline:raise Deadline

    def predict(self,entries):
        self.check()
        states=blind_states([v[0] for _,v in entries])
        started=time.perf_counter()
        if self.precision=='fp16':
            import torch
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
                values=self.model.batch_predict(states,self.device)
        else:
            values=self.model.batch_predict(states,self.device)
        q=np.asarray(values,dtype=float).reshape(-1)
        self.timings['inference_ms']+=(time.perf_counter()-started)*1000.
        self.timings['evaluated_candidates']+=len(states)
        self.predictions+=1
        if len(q)!=len(entries) or not np.isfinite(q).all():raise FloatingPointError('Invalid MCTS Q-values')
        return q

    def prepare(self,node):
        self.prepare_many([node])

    def prepare_many(self,nodes):
        """Evaluate independent frontier nodes together; preserve each ordering."""
        pending=[]; seen=set(); waiting_by_key={}; duplicates=[]
        for node in nodes:
            if node.entries is not None or id(node) in seen:continue
            seen.add(id(node));self.check()
            started=time.perf_counter()
            options=dict(allow_soft_drop=self.allow_soft_drop)
            if self.fast and type(node.board) is VersusBoard and (
                native_search.v12_enabled('paths') or native_search.v12_enabled('dedup')):
                options['search_only']=True
            node.entries=list(node.board.get_next_states(**options).items())
            self.timings['pathless_candidates']+=sum(v[1] is None for _,v in node.entries)
            self.timings['candidate_ms']+=(time.perf_counter()-started)*1000.
            if not node.entries:continue
            key=None
            if self.cache is not None:
                # Complete ordered masked candidate input, not just the board.
                cache_start=time.perf_counter()
                key=(self.precision,)+tuple(np.asarray(part,dtype=np.float32).tobytes()
                        for part in zip(*blind_states([v[0] for _,v in node.entries])))
                cached=self.cache.get(key)
                self.timings['cache_ms']+=(time.perf_counter()-cache_start)*1000.
                if cached is not None:
                    self.timings['cache_hits']+=1
                    self.assign(node,cached)
                    continue
                if self.fast and key in waiting_by_key:
                    duplicates.append((node,waiting_by_key[key]))
                    self.timings['cache_hits']+=1
                    continue
                waiting_by_key[key]=node
            pending.append((node,key))
        if not pending:return
        if self.batch_size:
            flat=[e for node,_ in pending for e in node.entries]
            values=np.concatenate([self.predict(flat[i:i+self.batch_size]) for i in range(0,len(flat),self.batch_size)])
            offset=0
            for node,key in pending:
                q=values[offset:offset+len(node.entries)];offset+=len(q)
                self.assign(node,q)
                if self.cache is not None:self.cache.put(key,q)
        else:
            for node,key in pending:
                q=self.predict(node.entries);self.assign(node,q)
                if self.cache is not None:self.cache.put(key,q)
        for node,source in duplicates:self.assign(node,source.q)

    def assign(self,node,q):
        node.q=q
        node.prior=priors(q,self.temperature)
        node.order=np.argsort(-q,kind='stable').tolist()
        node.potential=float(node.entries[0][1][0][1][-1]) if self.model.observation_version>=4 else 0.

    def child(self,node,i,entry=None):
        if i in node.children:return node.children[i]
        self.check()
        action,(_,sequence)=entry if entry is not None else node.entries[i]
        started=time.perf_counter()
        board=(node.board.clone_for_search() if self.fast and hasattr(node.board,'clone_for_search')
               else copy.deepcopy(node.board))
        try:
            if self.fast and entry is None:
                # Internal candidates were generated on exactly this board.
                # Root actions still replay their legal movement witnesses.
                if action[2]:board.hold_piece()
                if not board.game_over:
                    board.current_pos=list(action[0]);board.current_rotation=action[1]
                    if action[3]=='rotate':board.last_move='rotate'
                    elif sequence is None:
                        board.last_move='move' if action[3]=='other' else None
                    elif any(k in ('a','d','q','e') for k in sequence):board.last_move='move'
                    if not board.is_valid_position(board._get_rotated_piece(board.current_rotation),board.current_pos):
                        raise RuntimeError('Invalid internal landing')
                    board.hard_drop(board.current_pos,board.current_rotation)
            else:
                if sequence is None:raise RuntimeError('Root action has no executable movement witness')
                board.play_moves(action,move_seq=sequence,mode='realistic')
        except (RuntimeError,ValueError):
            # A hidden-row discrepancy can invalidate a live action in the
            # public simulation. Treat it as a failed sampled continuation.
            self.timings['simulation_ms']+=(time.perf_counter()-started)*1000.
            edge=Edge(None,-10.);node.children[i]=edge;self.expanded+=1
            return edge
        board.clock+=1/board.placement_rate
        if self.fast:
            state=native_search.search_garbage(board,node.rng_state)
            if state is None:
                rng=random.Random(node.rng_state);board.resolve_garbage(rng)
                state=rng.getrandbits(64)
        else:
            rng=random.Random(0);rng.setstate(node.rng_state)
            board.resolve_garbage(rng);state=rng.getstate()
        if board.observation_version==5:board.next_lock_clock=board.clock+1/board.placement_rate
        reward=min(1.,.05*board.last_sent+.025*board.last_cancelled)-10*board.game_over
        self.timings['simulation_ms']+=(time.perf_counter()-started)*1000.
        edge=Edge(Node(board,state),float(reward))
        node.children[i]=edge;self.expanded+=1
        return edge

    def select(self,node):
        allowed=node.order[:widening(node.visits,len(node.order),self.k,self.alpha)]
        # First rollout is greedy. Afterwards use PUCT; unexplored children
        # receive their neural estimate as first-play value.
        if node.visits==0:return allowed[0]
        def score(i):
            e=node.children.get(i)
            n=e.visits if e else 0
            q=e.total/n if n else float(node.q[i])+node.potential
            return q+self.exploration*float(node.prior[i])*math.sqrt(node.visits)/(1+n)
        return max(allowed,key=score)

    def rollout_steps(self,root,first,entry,depth):
        """Complete one fixed-depth simulation and back up discounted returns."""
        node=root;path=[];generated=0;named=False;placed=0
        for turn in range(depth):
            self.check()
            if turn:
                yield node
                if not node.entries:break
                i=self.select(node);e=self.child(node,i)
            else:e=self.child(node,first,entry)
            path.append((node,e));node=e.node
            if node is None:break
            placed+=1;generated+=node.board.last_sent+node.board.last_cancelled
            named|=node.board.last_lines==2 and node.board.last_spin=='T Full'
            if node.board.game_over:break
        if node is None or node.board.game_over:
            value=0.
        else:
            yield node
            value=float(node.q.max())+node.potential if node.entries else -10.
        # No Q summation: only actual discounted rewards plus one leaf value.
        for parent,edge in reversed(path):
            value=edge.reward+GAMMA*value
            edge.visits+=1;edge.total+=value;parent.visits+=1
        return dict(value=float(value),placements=placed,generated=int(generated),tsd=bool(named),
                    survived=bool(node is not None and not node.board.game_over and placed==depth and node.entries))

    def round(self,trees,roots,scenarios,entries,depth):
        jobs={(i,s):self.rollout_steps(trees[i,s],i,entries[i],depth) for i in roots for s in range(scenarios)}
        results={}
        if not self.batch_size:
            for key,job in jobs.items():
                while True:
                    try:self.prepare(next(job))
                    except StopIteration as stop:
                        results[key]=stop.value;break
            return results
        while jobs:
            waiting=[]
            for key,job in list(jobs.items()):
                self.check()
                try:waiting.append(next(job))
                except StopIteration as stop:
                    results[key]=stop.value;del jobs[key]
            self.prepare_many(waiting)
        return results


class EvaluationCache:
    """Bounded exact-input Q cache. Use only with unchanged weights."""
    def __init__(self,capacity=128):
        if capacity<1:raise ValueError('Positive cache capacity required')
        self.capacity=capacity;self.data=OrderedDict()
    def get(self,key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
    def put(self,key,value):
        self.data[key]=np.array(value,copy=True);self.data.move_to_end(key)
        while len(self.data)>self.capacity:self.data.popitem(last=False)
    def clear(self):self.data.clear()


def distinct_roots(board,entries,q,count):
    """Highest-Q representative per equivalent landing; preserve original indices.
    Hold choice and T-spin eligibility must match. Do not merge root witnesses
    when hidden cells or prior rotation could affect realistic public replay.
    """
    ordered=np.argsort(-q,kind='stable').tolist()
    if not native_search.v12_enabled('dedup') or any(any(r) for r in board.board[:board.hidden_rows]) or board.last_move=='rotate':
        return ordered[:count],0
    result=[];seen=set();duplicates=0
    for i in ordered:
        pos,rot,hold,last=entries[i][0]
        piece=(board.held_piece if board.held_piece!=-1 else board.queue[0]) if hold else board.current_piece
        key=(hold,piece,native_search.landing_key(piece,pos,rot,last))
        if key in seen:
            duplicates+=1
            continue
        seen.add(key);result.append(i)
        if len(result)==count:break
    return result,duplicates


def choose(board,entries,model,tracker,device='cpu',depth=7,root_width=4,scenarios=2,
           seed=0,*,simulations=4,exploration=.8,temperature=.15,widen_k=2.,widen_alpha=.5,
           time_limit_ms=None,root_backup='max',batch_size=0,cache=None,guard=None,allow_soft_drop=True):
    """PUCT inside each root/scenario tree; complete equal-budget rounds.

    Max of sampled returns per scenario matches beam's optimistic objective;
    mean backup is used within PUCT. Root mean is available as an alternative.
    The deadline is soft (a simulator/model call cannot be preempted).
    """
    if getattr(model,'algorithm',None)=='ppo':raise ValueError('MCTS needs Q-values')
    if not 1<=depth<=14 or min(root_width,scenarios,simulations)<1:raise ValueError('Invalid search counts')
    if not all(math.isfinite(x) for x in (exploration,temperature,widen_k,widen_alpha)) or exploration<0 or temperature<=0 or widen_k<=0 or not 0<widen_alpha<=1:raise ValueError('Invalid PUCT settings')
    if batch_size<0:raise ValueError('Invalid batch size')
    if root_backup not in ('max','mean'):raise ValueError('Invalid root backup')
    if time_limit_ms is not None and (not math.isfinite(time_limit_ms) or time_limit_ms<=0):raise ValueError('Invalid time budget')
    if not entries or tracker.queue!=list(board.queue):raise ValueError('No legal entries or stale public tracker')
    started=time.perf_counter()
    geometry_before=native_search.geometry_cache_info()
    # Always obtain a legal greedy fallback, even when the budget is tiny.
    if cache is None and native_search.fast_engine():cache=EvaluationCache(128)
    search=Search(model,device,temperature,exploration,widen_k,widen_alpha,None,batch_size,cache,guard,allow_soft_drop)
    q=search.predict(entries);baseline=int(q.argmax())
    roots,search.timings['root_duplicates']=distinct_roots(board,entries,q,root_width)
    deadline=None if time_limit_ms is None else started+time_limit_ms/1000.
    search.deadline=deadline
    trees={};results={};complete=0
    try:
        for s in range(scenarios):
            search.check()
            sim=sampled_board(board,tracker,2*(depth+2)+7,seed+s)
            state=((seed+s+90000)&((1<<64)-1) if search.fast else random.Random(seed+s+90000).getstate())
            for i in roots:
                trees[i,s]=Node(sim,state)
                results[i,s]=[]
        for _ in range(simulations):
            round_results=search.round(trees,roots,scenarios,entries,depth)
            # Discard an incomplete round for root comparisons.
            for key,r in round_results.items():results[key].append(r)
            complete+=1
    except Deadline:pass
    scores=[];details=[]
    if complete:
        for i in roots:
            best=[max(results[i,s],key=lambda r:r['value']) for s in range(scenarios)]
            values=[max(r['value'] for r in results[i,s]) if root_backup=='max' else
                    float(np.mean([r['value'] for r in results[i,s]])) for s in range(scenarios)]
            scores.append(float(np.mean(values)))
            details.append(dict(index=int(i),scenario_best=best,scenario_values=values))
        selected=int(roots[int(np.argmax(scores))])
    else:selected=baseline
    geometry_after=native_search.geometry_cache_info()
    return selected,dict(method='mcts',baseline=baseline,roots=[int(i) for i in roots],
        geometry_cache_hits=geometry_after.hits-geometry_before.hits,
        geometry_cache_misses=geometry_after.misses-geometry_before.misses,
        scores=scores,root_details=details,expanded=search.expanded,predictions=search.predictions,
        depth=depth,scenarios=scenarios,completed_rounds=complete,requested_rounds=simulations,
        completed_rollouts=complete*len(roots)*scenarios,selected_q=float(q[selected]),
        root_backup=root_backup,**search.timings,elapsed_ms=(time.perf_counter()-started)*1000.,
        opponent_assumption='no_new_actions',observation_adapter='mask_opponent_summaries',
        root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
