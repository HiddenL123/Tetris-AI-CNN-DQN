"""Opt-in sampled seven-bag beam planner. No private queue/RNG information.

Requires observing the game from its known bag boundary. Future opponent attacks
are not simulated. Sample-specific future decisions make this an optimistic
approximation, not an exact partially observed multiplayer search.
"""
import copy
import random
import numpy as np


def blind_states(states):
    """Explicit evaluation adapter for legacy v3/4/5 inputs; never mutate replay.

    Offsets20:23 are opponent height, opponent pending, and opponent rate.
    Own pending garbage and every rule feature remain available. Existing
    weights were not trained with this mask, so this is not a retrained model.
    """
    result=[]
    for board,scalars,action in states:
        masked=np.array(scalars,copy=True)
        masked[20:23]=0
        result.append((board,masked,action))
    return result


class PublicBagTracker:
    def __init__(self,current,queue):
        self.remaining=set(range(7))
        self.queue=list(queue)
        for piece in [current,*queue]:self._observe(piece)

    def _observe(self,piece):
        if not self.remaining:self.remaining=set(range(7))
        if piece not in self.remaining:
            raise ValueError('Observed stream violates known seven-bag boundary')
        self.remaining.remove(piece)

    def advance(self,queue,draws):
        queue=list(queue)
        if draws not in (1,2) or self.queue[draws:]!=queue[:-draws]:
            raise ValueError('Preview shift does not match observed draw count')
        for piece in queue[-draws:]:self._observe(piece)
        self.queue=queue

    def sample(self,count,rng):
        result=[]
        remaining=sorted(self.remaining)
        while len(result)<count:
            rng.shuffle(remaining)
            result.extend(remaining)
            remaining=list(range(7))
        return result[:count]


def sampled_board(board,tracker,count,seed):
    result=copy.deepcopy(board)
    result.board[:result.hidden_rows]=[[0]*result.BOARD_WIDTH for _ in range(result.hidden_rows)]
    result.bag=tracker.sample(count,random.Random(seed))
    result.piece_rng=random.Random(seed)
    result.opponent_height=result.opponent_pending=result.opponent_rate=0.
    return result


def choose(board,entries,model,tracker,device='cpu',depth=7,width=2,root_width=3,scenarios=2,seed=0):
    if getattr(model,'algorithm',None)=='ppo':
        raise ValueError('PPO policy logits are not Q-values; PPO search integration is not implemented')
    if not 1<=depth<=14 or min(width,root_width,scenarios)<1:
        raise ValueError('Depth must be1..14 and widths/scenarios positive')
    if tracker.queue!=list(board.queue):raise ValueError('Public tracker is stale')
    predict=lambda es:np.asarray(model.batch_predict(blind_states([v[0] for _,v in es]),device))
    root_values=predict(entries)
    roots=np.argsort(-root_values,kind='stable')[:root_width]
    totals=[]
    expanded=0
    for root_index in roots:
        sample_scores=[]
        for scenario in range(scenarios):
            scenario_seed=seed+scenario
            sim=sampled_board(board,tracker,2*(depth+2)+7,scenario_seed)
            beam=[(0.,sim,random.Random(scenario_seed+90000).getstate(),None,None)]
            finished=[]
            for turn in range(depth):
                children=[]
                for accumulated,parent,rng_state,cached_entries,cached_q in beam:
                    if turn==0:
                        candidates=[entries[int(root_index)]]
                    else:
                        candidates=cached_entries
                        if not candidates:
                            finished.append(accumulated-(.99**turn)*10)
                            continue
                        q=cached_q
                        candidates=[candidates[i] for i in np.argsort(-q,kind='stable')[:width]]
                    for action,(_,sequence) in candidates:
                        child=copy.deepcopy(parent)
                        rng=random.Random();rng.setstate(rng_state)
                        try:
                            child.play_moves(action,move_seq=sequence,mode='realistic')
                        except RuntimeError:
                            # Public-board simulation may differ from hidden-root legality.
                            continue
                        expanded+=1
                        child.clock+=1/child.placement_rate
                        child.resolve_garbage(rng)
                        if child.observation_version==5:
                            child.next_lock_clock=child.clock+1/child.placement_rate
                        reward=min(1.,.05*child.last_sent+.025*child.last_cancelled)
                        value=accumulated+(.99**turn)*(reward-10*child.game_over)
                        if child.game_over:
                            finished.append(value)
                            continue
                        future=list(child.get_next_states().items())
                        if not future:
                            finished.append(value-(.99**(turn+1))*10)
                            continue
                        q=predict(future)
                        # Q includes the next action reward. Undo current potential
                        # only once, then discount the leaf value after simulated rewards.
                        potential=float(future[0][1][0][1][-1]) if model.observation_version>=4 else 0.
                        score=value+(.99**(turn+1))*(float(q.max())+potential)
                        children.append((score,value,child,rng.getstate(),future,q))
                children.sort(key=lambda x:x[0],reverse=True)
                if turn==depth-1:
                    finished.extend(x[0] for x in children[:width])
                beam=[(value,b,rng_state,future,q) for _,value,b,rng_state,future,q in children[:width]]
                if not beam:break
            sample_scores.append(max(finished,default=-10.))
        totals.append(float(np.mean(sample_scores)))
    if not totals:raise ValueError('No legal root candidates')
    selected=int(roots[int(np.argmax(totals))])
    return selected,dict(baseline=int(root_values.argmax()),roots=[int(i) for i in roots],
                         scores=totals,expanded=expanded,depth=depth,scenarios=scenarios,
                         selected_q=float(root_values[selected]),opponent_assumption='no_new_actions',
                         observation_adapter='mask_opponent_summaries',
                         root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
