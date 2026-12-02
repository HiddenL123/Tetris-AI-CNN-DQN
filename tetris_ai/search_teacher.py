"""Preview-limited local rollout teacher; not an omniscient battle search."""
import copy
import random
import numpy as np
from .multiplayer import heuristic_choice


def public_board(board):
    result = copy.deepcopy(board)
    result.board[:result.hidden_rows] = [[0]*result.BOARD_WIDTH for _ in range(result.hidden_rows)]
    # Never read or expose the real bag order or future RNG. Unknown preview
    # cells stay -1, matching the existing observation's unknown-piece marker.
    result.bag = [-1]*32
    result.piece_rng = random.Random(0)
    return result


def predict(model, entries, device):
    return np.asarray(model.batch_predict([value[0] for _,value in entries],device))


def choose(board, entries, model, device='cuda', depth=3, width=6, scenarios=2):
    if not 1 <= depth <= 3 or width < 1 or scenarios < 1:
        raise ValueError('Teacher supports depth 1-3 with positive width/scenarios')
    values = predict(model, entries, device)
    baseline = int(values.argmax())
    shortlist = list(np.argsort(-values,kind='stable')[:width])
    for style in ('defensive','aggressive'):
        action,_ = heuristic_choice(dict(entries),style)
        index = next(i for i,(key,_) in enumerate(entries) if key==action)
        if index not in shortlist: shortlist.append(index)
    scores = []
    root = public_board(board)
    for index in shortlist:
        returns=[]
        for scenario in range(scenarios):
            sim=copy.deepcopy(root)
            garbage_rng=random.Random(91000+scenario)
            total,multiplier=0.,1.
            selected=entries[index]
            for turn in range(depth):
                action,(_,sequence)=selected
                sim.play_moves(action,move_seq=sequence,mode='fast')
                if sim.current_piece < 0:
                    raise AssertionError('Teacher exhausted known preview')
                sim.clock += 1/sim.placement_rate
                sim.resolve_garbage(garbage_rng)
                base=min(1.,.05*sim.last_sent+.025*sim.last_cancelled)
                if sim.game_over: base-=10.
                total+=multiplier*base
                multiplier*=.99
                if sim.game_over: break
                following=list(sim.get_next_states().items())
                q=predict(model,following,device)
                best=int(q.argmax())
                if turn==depth-1:
                    # Q includes the next action's reward. Convert the shaped
                    # value to base-return units before adding the leaf value.
                    total+=multiplier*(q[best]+float(following[best][1][0][1][-1]))
                else:
                    selected=following[best]
            returns.append(total)
        scores.append(float(np.mean(returns)))
    selected=int(shortlist[int(np.argmax(scores))])
    return selected, dict(indices=[int(i) for i in shortlist],scores=scores,
                          baseline=baseline,baseline_q=values[shortlist].tolist())
