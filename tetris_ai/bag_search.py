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


def sampled_board(board,tracker,count,seed,*,packed=False):
    from . import native_search
    result=(board.clone_for_search() if native_search.fast_engine() and hasattr(board,'clone_for_search')
            else copy.deepcopy(board))
    from .packed_board import PackedBoard
    if isinstance(result.board,PackedBoard):
        rows=result.board.rows.copy()
        rows[:result.hidden_rows]=0
        result.board=PackedBoard.from_rows(rows) if packed else np.asarray(PackedBoard.from_rows(rows)).tolist()
    else:
        result.board[:result.hidden_rows]=[[0]*result.BOARD_WIDTH for _ in range(result.hidden_rows)]
    if packed and not isinstance(result.board,PackedBoard):
        from .multiplayer import VersusBoard
        from .packed_board import PackedBoard
        if type(result) is VersusBoard and not hasattr(result,'garbage_origin') and 'KICKS' not in result.__dict__:
            result.board=PackedBoard.from_dense(result.board)
    result.bag=tracker.sample(count,random.Random(seed))
    result.piece_rng=random.Random(seed)
    result.opponent_height=result.opponent_pending=result.opponent_rate=0.
    return result


def choose(board,entries,model,tracker,device='cpu',depth=7,width=2,root_width=3,scenarios=2,seed=0,*,batch_size=0,
           attack_scale=1.,leaf_scale=1.,greedy_mix=0.,hole_cost=0.,reuse=False,method='beam',simulations=4,exploration=.8,temperature=.15,
           widen_k=2.,widen_alpha=.5,time_limit_ms=None,root_backup='max',cache=None,measure_coverage=False):
    """Optional inference variants. Reuse is scoped to a single decision and frozen policy."""
    if method=='mcts':
        from .mcts_search import choose as mcts_choose
        if attack_scale!=1. or leaf_scale!=1. or greedy_mix or hole_cost or reuse:
            raise ValueError('Beam-specific options not supported by MCTS')
        return mcts_choose(board,entries,model,tracker,device,depth,root_width,scenarios,seed,
                           simulations=simulations,exploration=exploration,temperature=temperature,
                           widen_k=widen_k,widen_alpha=widen_alpha,time_limit_ms=time_limit_ms,root_backup=root_backup,batch_size=batch_size,cache=cache,measure_coverage=measure_coverage)
    if method!='beam':raise ValueError('Unknown planner')
    if cache is not None or measure_coverage:raise ValueError('Session cache and coverage supported only by MCTS')
    if time_limit_ms is not None:raise ValueError('Time budget is supported by MCTS only')
    if getattr(model,'algorithm',None)=='ppo':
        raise ValueError('PPO policy logits are not Q-values; PPO search integration is not implemented')
    if not 1<=depth<=14 or min(width,root_width,scenarios)<1:
        raise ValueError('Depth must be1..14 and widths/scenarios positive')
    if batch_size<0 or not 0<=greedy_mix<=1 or min(attack_scale,leaf_scale,hole_cost)<0:
        raise ValueError('Invalid search options')
    if tracker.queue!=list(board.queue):raise ValueError('Public tracker is stale')
    cache = {}
    def predict(es):
        states = blind_states([v[0] for _,v in es])
        if not reuse:
            return np.asarray(model.batch_predict(states,device))
        # Compare the complete ordered input, including queue, hold, rule and action features.
        key = tuple(np.asarray(part,dtype=np.float32).tobytes() for part in zip(*states))
        if key not in cache:
            cache[key] = np.asarray(model.batch_predict(states,device))
        return cache[key]
    root_values=predict(entries)
    roots=np.argsort(-root_values,kind='stable')[:root_width]
    # Per-root beams stay independent. Only the network calls share a batch.
    beams = {}
    finished = {}
    expanded = 0
    for root_index in roots:
        for scenario in range(scenarios):
            key = (root_index, scenario)
            scenario_seed = seed + scenario
            sim = sampled_board(board, tracker, 2*(depth+2)+7, scenario_seed)
            beams[key] = [(0., sim, random.Random(scenario_seed+90000).getstate(), None, None)]
            finished[key] = []
    for turn in range(depth):
        pending = []
        children = {k: [] for k in beams}
        for key, beam in beams.items():
            root_index, _ = key
            for accumulated,parent,rng_state,cached_entries,cached_q in beam:
                if turn==0:
                    candidates=[entries[int(root_index)]]
                else:
                    candidates=cached_entries
                    if not candidates:
                        finished[key].append(accumulated-(.99**turn)*10)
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
                    value=accumulated+(.99**turn)*(attack_scale*reward-10*child.game_over)
                    if child.game_over:
                        finished[key].append(value)
                        continue
                    future=list(child.get_next_states().items())
                    if not future:
                        finished[key].append(value-(.99**(turn+1))*10)
                        continue
                    pending.append((key, value, child, rng.getstate(), future))
        if not pending:
            break
        if batch_size:
            flat = [entry for *_, future in pending for entry in future]
            values = np.concatenate([predict(flat[i:i+batch_size]) for i in range(0,len(flat),batch_size)])
            offset = 0
        for key, value, child, state, future in pending:
            if batch_size:
                q = values[offset:offset+len(future)]
                offset += len(future)
            else:
                q = predict(future)
            # Undo the current potential once before discounting the leaf.
            potential = float(future[0][1][0][1][-1]) if model.observation_version>=4 else 0.
            leaf = leaf_scale * (float(q.max()) + potential)
            if hole_cost:
                from .learning import board_health
                leaf -= hole_cost * board_health(child.board[child.hidden_rows:])['holes']
            score = value + (.99**(turn+1))*leaf
            children[key].append((score,value,child,state,future,q))
        beams = {}
        for key, group in children.items():
            best = sorted(group,key=lambda x:x[0],reverse=True)[:width]
            if turn==depth-1:
                finished[key].extend(row[0] for row in best)
            elif best:
                beams[key] = [row[1:] for row in best]
    totals = []
    for root in roots:
        scores = [max(finished[root,i],default=-10.) for i in range(scenarios)]
        totals.append((1-greedy_mix)*float(np.mean(scores)) + greedy_mix*float(root_values[root]))
    if not totals:raise ValueError('No legal root candidates')
    selected=int(roots[int(np.argmax(totals))])
    return selected,dict(baseline=int(root_values.argmax()),roots=[int(i) for i in roots],
                         scores=totals,expanded=expanded,depth=depth,scenarios=scenarios,
                         selected_q=float(root_values[selected]),opponent_assumption='no_new_actions',
                         observation_adapter='mask_opponent_summaries',
                         root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
