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

import numpy as np

from .bag_search import blind_states, sampled_board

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
    def __init__(self,model,device,temperature,exploration,k,alpha,deadline):
        self.model=model;self.device=device;self.temperature=temperature
        self.exploration=exploration;self.k=k;self.alpha=alpha;self.deadline=deadline
        self.expanded=0;self.predictions=0

    def check(self):
        if self.deadline is not None and time.perf_counter()>=self.deadline:raise Deadline

    def predict(self,entries):
        self.check()
        q=np.asarray(self.model.batch_predict(blind_states([v[0] for _,v in entries]),self.device),dtype=float).reshape(-1)
        self.predictions+=1
        if len(q)!=len(entries) or not np.isfinite(q).all():raise FloatingPointError('Invalid MCTS Q-values')
        return q

    def prepare(self,node):
        if node.entries is not None:return
        self.check()
        node.entries=list(node.board.get_next_states().items())
        if not node.entries:return
        node.q=self.predict(node.entries)
        node.prior=priors(node.q,self.temperature)
        node.order=np.argsort(-node.q,kind='stable').tolist()
        node.potential=float(node.entries[0][1][0][1][-1]) if self.model.observation_version>=4 else 0.

    def child(self,node,i,entry=None):
        if i in node.children:return node.children[i]
        self.check()
        action,(_,sequence)=entry if entry is not None else node.entries[i]
        board=copy.deepcopy(node.board)
        rng=random.Random();rng.setstate(node.rng_state)
        try:
            board.play_moves(action,move_seq=sequence,mode='realistic')
        except RuntimeError:
            # A hidden-row discrepancy can invalidate a live action in the
            # public simulation. Treat it as a failed sampled continuation.
            edge=Edge(None,-10.);node.children[i]=edge;self.expanded+=1
            return edge
        board.clock+=1/board.placement_rate
        board.resolve_garbage(rng)
        if board.observation_version==5:board.next_lock_clock=board.clock+1/board.placement_rate
        reward=min(1.,.05*board.last_sent+.025*board.last_cancelled)-10*board.game_over
        edge=Edge(Node(board,rng.getstate()),float(reward))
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

    def rollout(self,root,first,entry,depth):
        """Complete one fixed-depth simulation and back up discounted returns."""
        node=root;path=[];generated=0;named=False;placed=0
        for turn in range(depth):
            self.check()
            if turn:
                self.prepare(node)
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
            self.prepare(node)
            value=float(node.q.max())+node.potential if node.entries else -10.
        # No Q summation: only actual discounted rewards plus one leaf value.
        for parent,edge in reversed(path):
            value=edge.reward+GAMMA*value
            edge.visits+=1;edge.total+=value;parent.visits+=1
        return dict(value=float(value),placements=placed,generated=int(generated),tsd=bool(named),
                    survived=bool(node is not None and not node.board.game_over and placed==depth and node.entries))


def choose(board,entries,model,tracker,device='cpu',depth=7,root_width=4,scenarios=2,
           seed=0,*,simulations=4,exploration=.8,temperature=.15,widen_k=2.,widen_alpha=.5,
           time_limit_ms=None,root_backup='max'):
    """PUCT inside each root/scenario tree; complete equal-budget rounds.

    Max of sampled returns per scenario matches beam's optimistic objective;
    mean backup is used within PUCT. Root mean is available as an alternative.
    The deadline is soft (a simulator/model call cannot be preempted).
    """
    if getattr(model,'algorithm',None)=='ppo':raise ValueError('MCTS needs Q-values')
    if not 1<=depth<=14 or min(root_width,scenarios,simulations)<1:raise ValueError('Invalid search counts')
    if not all(math.isfinite(x) for x in (exploration,temperature,widen_k,widen_alpha)) or exploration<0 or temperature<=0 or widen_k<=0 or not 0<widen_alpha<=1:raise ValueError('Invalid PUCT settings')
    if root_backup not in ('max','mean'):raise ValueError('Invalid root backup')
    if time_limit_ms is not None and (not math.isfinite(time_limit_ms) or time_limit_ms<=0):raise ValueError('Invalid time budget')
    if not entries or tracker.queue!=list(board.queue):raise ValueError('No legal entries or stale public tracker')
    started=time.perf_counter()
    # Always obtain a legal greedy fallback, even when the budget is tiny.
    search=Search(model,device,temperature,exploration,widen_k,widen_alpha,None)
    q=search.predict(entries);baseline=int(q.argmax())
    roots=np.argsort(-q,kind='stable')[:root_width].tolist()
    deadline=None if time_limit_ms is None else started+time_limit_ms/1000.
    search.deadline=deadline
    trees={};results={};complete=0
    try:
        for s in range(scenarios):
            search.check()
            sim=sampled_board(board,tracker,2*(depth+2)+7,seed+s)
            state=random.Random(seed+s+90000).getstate()
            for i in roots:
                trees[i,s]=Node(sim,state)
                results[i,s]=[]
        for _ in range(simulations):
            round_results={}
            for i in roots:
                for s in range(scenarios):
                    round_results[i,s]=search.rollout(trees[i,s],i,entries[i],depth)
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
    return selected,dict(method='mcts',baseline=baseline,roots=[int(i) for i in roots],
        scores=scores,root_details=details,expanded=search.expanded,predictions=search.predictions,
        depth=depth,scenarios=scenarios,completed_rounds=complete,requested_rounds=simulations,
        completed_rollouts=complete*len(roots)*scenarios,selected_q=float(q[selected]),
        root_backup=root_backup,elapsed_ms=(time.perf_counter()-started)*1000.,
        opponent_assumption='no_new_actions',observation_adapter='mask_opponent_summaries',
        root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
