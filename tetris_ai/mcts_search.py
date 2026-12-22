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
from .packed_board import PackedBoard
from .search_cache import BoundedCache, candidate_key, compact_board, expansion_key, graph_key, model_stamp

GAMMA=.99


def widening(visits,count,k=2.,alpha=.5):
    return min(count,max(1,math.ceil(k*(visits+1)**alpha)))


def priors(q,temperature):
    q=np.asarray(q,dtype=float)
    p=np.exp(np.clip((q-q.max())/temperature,-60.,0.))
    return p/p.sum()


@dataclass(slots=True)
class Edge:
    node: object
    reward: float
    visits: int=0
    total: float=0.
    arena_id: int=-1


@dataclass(slots=True)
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
    remaining: object=None
    arena_id: int=-1
    native_order: object=None


class Deadline(Exception):
    pass


class Search:
    def __init__(self,model,device,temperature,exploration,k,alpha,deadline,batch_size=0,cache=None,guard=None,allow_soft_drop=True,measure_coverage=False):
        self.model=model;self.device=device;self.temperature=temperature
        self.exploration=exploration;self.k=k;self.alpha=alpha;self.deadline=deadline
        self.expanded=0;self.predictions=0
        self.fast=native_search.fast_engine()
        self.precision=native_search.mcts_precision()
        if self.precision=='fp16' and str(device).split(':')[0]!='cuda':
            raise ValueError('FP16 MCTS inference requires a CUDA device')
        self.batch_size=batch_size;self.cache=cache;self.guard=guard;self.allow_soft_drop=allow_soft_drop
        self.sample_cache=cache.samples if cache is not None and native_search.v13_enabled('qcache') else None
        self.expansion_cache=cache.expansions if cache is not None and native_search.v13_enabled('persistent') else None
        self.graph={} if native_search.v13_enabled('graph') else None
        self.arena=native_search.NativeArena() if native_search.arena_enabled() else None
        self.coverage=(set(),set(),set()) if measure_coverage else None
        self.timings=dict(candidate_ms=0.,inference_ms=0.,simulation_ms=0.,cache_hits=0,evaluated_candidates=0,
                          cache_ms=0.,pathless_candidates=0,root_duplicates=0,
                          sample_hits=0,sample_misses=0,frontier_duplicates=0,
                          graph_hits=0,graph_nodes=0,expansion_hits=0,expansion_misses=0)

    def check(self):
        if self.guard is not None:self.guard()
        if self.deadline is not None and time.perf_counter()>=self.deadline:raise Deadline

    def _predict_states(self,states):
        self.check()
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
        if len(q)!=len(states) or not np.isfinite(q).all():raise FloatingPointError('Invalid MCTS Q-values')
        return q

    def predict(self,entries,*,limit=0):
        self.check()
        states=blind_states([v[0] for _,v in entries])
        if self.sample_cache is None:
            if limit:
                return np.concatenate([self._predict_states(states[i:i+limit]) for i in range(0,len(states),limit)])
            return self._predict_states(states)
        # Gather misses over the entire frontier BEFORE splitting into GPU
        # batches. One Q per exact input; scatter to the original ordering.
        start=time.perf_counter()
        result=np.empty(len(states),dtype=float)
        misses={};pending=[];keys=[]
        for i,state in enumerate(states):
            key=candidate_key(state)
            value=self.sample_cache.get(key)
            if value is not None:
                result[i]=value;self.timings['sample_hits']+=1
            elif key in misses:
                misses[key].append(i);self.timings['frontier_duplicates']+=1
            else:
                misses[key]=[i];pending.append(state);keys.append(key)
        self.timings['sample_misses']+=len(pending)
        self.timings['cache_ms']+=(time.perf_counter()-start)*1000.
        size=limit or max(1,len(pending))
        for offset in range(0,len(pending),size):
            q=self._predict_states(pending[offset:offset+size])
            start=time.perf_counter()
            for key,value in zip(keys[offset:offset+size],q):
                self.sample_cache.put(key,float(value))
                result[misses[key]]=value
            self.timings['cache_ms']+=(time.perf_counter()-start)*1000.
        return result

    @staticmethod
    def standard(board):
        return type(board) is VersusBoard and not hasattr(board,'garbage_origin') and 'KICKS' not in board.__dict__

    def intern(self,board,rng,remaining):
        standard=self.standard(board)
        started=time.perf_counter()
        key=graph_key(board,rng,remaining,self.allow_soft_drop) if standard and (self.graph is not None or self.coverage is not None) else None
        if self.coverage is not None and standard:
            public=expansion_key(board,self.allow_soft_drop)
            self.coverage[0].add(compact_board(board.board))
            self.coverage[1].add(public)
            if key is not None:self.coverage[2].add(key)
        if self.graph is None or not standard:
            if self.coverage is not None:self.timings['cache_ms']+=(time.perf_counter()-started)*1000.
            return Node(board,rng,remaining=remaining)
        existing=self.graph.get(key) if key is not None else None
        if existing is not None:
            self.timings['graph_hits']+=1
            self.timings['cache_ms']+=(time.perf_counter()-started)*1000.
            return existing
        node=Node(board,rng,remaining=remaining)
        if key is not None and len(self.graph)<8192:
            self.graph[key]=node;self.timings['graph_nodes']+=1
        self.timings['cache_ms']+=(time.perf_counter()-started)*1000.
        return node

    def node_id(self,node):
        if node.arena_id<0:node.arena_id=self.arena.node()
        return node.arena_id

    def attach(self,node,i,edge):
        if self.arena is not None:
            edge.arena_id=self.arena.edge(self.node_id(node),i,edge.reward)
        node.children[i]=edge;self.expanded+=1
        return edge

    def prepare(self,node):
        self.prepare_many([node])

    def prepare_many(self,nodes):
        """Evaluate independent frontier nodes together; preserve each ordering."""
        pending=[]; seen=set(); waiting_by_key={}; duplicates=[]
        waiting_public={};public_duplicates=[]
        for node in nodes:
            if node.entries is not None or id(node) in seen:continue
            seen.add(id(node));self.check()
            public=None
            if self.expansion_cache is not None and self.standard(node.board):
                started=time.perf_counter()
                public=expansion_key(node.board,self.allow_soft_drop)
                saved=self.expansion_cache.get(public)
                self.timings['cache_ms']+=(time.perf_counter()-started)*1000.
                if saved is not None:
                    node.entries,q=saved
                    if len(node.entries):self.assign(node,q)
                    self.timings['expansion_hits']+=1
                    continue
                if public in waiting_public:
                    public_duplicates.append((node,waiting_public[public]))
                    self.timings['expansion_hits']+=1
                    continue
                waiting_public[public]=node
                self.timings['expansion_misses']+=1
            started=time.perf_counter()
            options=dict(allow_soft_drop=self.allow_soft_drop)
            if self.fast and type(node.board) is VersusBoard and (
                native_search.v12_enabled('paths') or native_search.v12_enabled('dedup')):
                options['search_only']=True
            node.entries=list(node.board.get_next_states(**options).items())
            self.timings['pathless_candidates']+=sum(v[1] is None for _,v in node.entries)
            self.timings['candidate_ms']+=(time.perf_counter()-started)*1000.
            if not node.entries:
                if public is not None:self.expansion_cache.put(public,(node.entries,None))
                continue
            key=None
            if self.cache is not None and self.sample_cache is None:
                # Complete ordered masked candidate input, not just the board.
                cache_start=time.perf_counter()
                key=(self.precision,)+tuple(np.asarray(part,dtype=np.float32).tobytes()
                        for part in zip(*blind_states([v[0] for _,v in node.entries])))
                cached=self.cache.get(key)
                self.timings['cache_ms']+=(time.perf_counter()-cache_start)*1000.
                if cached is not None:
                    self.timings['cache_hits']+=1
                    self.assign(node,cached)
                    if public is not None:self.expansion_cache.put(public,(node.entries,node.q.copy()))
                    continue
                if self.fast and key in waiting_by_key:
                    duplicates.append((node,waiting_by_key[key],public))
                    self.timings['cache_hits']+=1
                    continue
                waiting_by_key[key]=node
            pending.append((node,key,public))
        if pending and self.batch_size:
            flat=[e for node,_,_ in pending for e in node.entries]
            values=self.predict(flat,limit=self.batch_size)
            offset=0
            for node,key,public in pending:
                q=values[offset:offset+len(node.entries)];offset+=len(q)
                self.assign(node,q)
                if key is not None:self.cache.put(key,q)
                if public is not None:self.expansion_cache.put(public,(node.entries,node.q.copy()))
        else:
            for node,key,public in pending:
                q=self.predict(node.entries);self.assign(node,q)
                if key is not None:self.cache.put(key,q)
                if public is not None:self.expansion_cache.put(public,(node.entries,node.q.copy()))
        for node,source,public in duplicates:
            self.assign(node,source.q)
            if public is not None:self.expansion_cache.put(public,(node.entries,node.q.copy()))
        for node,source in public_duplicates:
            node.entries=source.entries
            if len(node.entries):self.assign(node,source.q)

    def assign(self,node,q):
        node.q=q
        node.prior=priors(q,self.temperature)
        node.order=np.argsort(-q,kind='stable').tolist()
        if self.arena is not None:
            node.native_order=np.asarray(node.order,dtype=np.int32)
            node.q=np.ascontiguousarray(q,dtype=np.float64)
            node.prior=np.ascontiguousarray(node.prior,dtype=np.float64)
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
            return self.attach(node,i,Edge(None,-10.))
        board.clock+=1/board.placement_rate
        if self.fast:
            state=native_search.search_garbage(board,node.rng_state)
            if state is None:
                if isinstance(board.board,PackedBoard):raise RuntimeError('Packed garbage kernel rejected sampled state')
                rng=random.Random(node.rng_state);board.resolve_garbage(rng)
                state=rng.getrandbits(64)
        else:
            rng=random.Random(0);rng.setstate(node.rng_state)
            board.resolve_garbage(rng);state=rng.getstate()
        if board.observation_version==5:board.next_lock_clock=board.clock+1/board.placement_rate
        reward=min(1.,.05*board.last_sent+.025*board.last_cancelled)-10*board.game_over
        self.timings['simulation_ms']+=(time.perf_counter()-started)*1000.
        remaining=None if node.remaining is None else node.remaining-1
        edge=Edge(self.intern(board,state,remaining),float(reward))
        return self.attach(node,i,edge)

    def select(self,node):
        if self.arena is not None:
            return self.arena.select(self.node_id(node),node.native_order,node.q,node.prior,
                                     node.potential,self.exploration,self.k,self.alpha)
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
        if self.arena is not None and path:
            value=self.arena.backup([edge.arena_id for _,edge in path],value,GAMMA)
        else:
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
        self.samples=BoundedCache(32768)
        self.expansions=BoundedCache(capacity)
        self.stamp=None;self.model=None;self.native_session=None
    def bind(self,model,device):
        config=repr(native_search.engine_config())
        stamp=model_stamp(model,device,native_search.mcts_precision(),config)
        if stamp is None or self.model is not model or stamp!=self.stamp or getattr(model,'training',False):
            self.clear()
        self.stamp=stamp;self.model=model
    def get(self,key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
    def put(self,key,value):
        self.data[key]=np.array(value,copy=True);self.data.move_to_end(key)
        while len(self.data)>self.capacity:self.data.popitem(last=False)
    def clear(self):
        self.data.clear();self.samples.clear();self.expansions.clear();self.stamp=None;self.model=None
        self.native_session=None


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
           time_limit_ms=None,root_backup='max',batch_size=0,cache=None,guard=None,allow_soft_drop=True,measure_coverage=False):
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
    if native_search.full_enabled():
        from .native_full_search import choose_full, supports
        if not supports(board):
            raise ValueError('Full native MCTS requires a standard 22x10 VersusBoard, FP32, exact bit-parallel kernels and V1.3 Q/expansion caching')
        if cache is None:cache=EvaluationCache(128)
        cache.bind(model,device)
        return choose_full(board,entries,model,tracker,device,depth,root_width,scenarios,seed,
            simulations=simulations,exploration=exploration,temperature=temperature,widen_k=widen_k,
            widen_alpha=widen_alpha,time_limit_ms=time_limit_ms,root_backup=root_backup,batch_size=batch_size,
            cache=cache,guard=guard,allow_soft_drop=allow_soft_drop,measure_coverage=measure_coverage)
    started=time.perf_counter()
    geometry_before=native_search.geometry_cache_info()
    # Always obtain a legal greedy fallback, even when the budget is tiny.
    if cache is None and native_search.fast_engine():cache=EvaluationCache(128)
    if cache is not None and any(native_search.v13_enabled(f) for f in native_search.V13_FEATURES):
        cache.bind(model,device)
    search=Search(model,device,temperature,exploration,widen_k,widen_alpha,None,batch_size,cache,guard,allow_soft_drop,measure_coverage)
    q=search.predict(entries);baseline=int(q.argmax())
    roots,search.timings['root_duplicates']=distinct_roots(board,entries,q,root_width)
    deadline=None if time_limit_ms is None else started+time_limit_ms/1000.
    search.deadline=deadline
    trees={};results={};complete=0
    try:
        for s in range(scenarios):
            search.check()
            sim=sampled_board(board,tracker,2*(depth+2)+7,seed+s,packed=native_search.packed_enabled())
            state=((seed+s+90000)&((1<<64)-1) if search.fast else random.Random(seed+s+90000).getstate())
            for i in roots:
                trees[i,s]=Node(sim,state,remaining=depth)
                results[i,s]=[]
        for _ in range(simulations):
            round_results=search.round(trees,roots,scenarios,entries,depth)
            # Discard an incomplete round for root comparisons.
            for key,r in round_results.items():results[key].append(r)
            complete+=1
    except Deadline:pass
    finally:
        if search.arena is not None:search.arena.close()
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
    coverage=tuple(map(len,search.coverage)) if search.coverage is not None else (0,0,0)
    return selected,dict(method='mcts',baseline=baseline,roots=[int(i) for i in roots],
        unique_boards=coverage[0],unique_public_states=coverage[1],unique_sampled_states=coverage[2],
        geometry_cache_hits=geometry_after.hits-geometry_before.hits,
        geometry_cache_misses=geometry_after.misses-geometry_before.misses,
        scores=scores,root_details=details,expanded=search.expanded,predictions=search.predictions,
        depth=depth,scenarios=scenarios,completed_rounds=complete,requested_rounds=simulations,
        completed_rollouts=complete*len(roots)*scenarios,selected_q=float(q[selected]),
        root_backup=root_backup,**search.timings,elapsed_ms=(time.perf_counter()-started)*1000.,
        opponent_assumption='no_new_actions',observation_adapter='mask_opponent_summaries',
        root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
