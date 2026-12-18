"""Matched standalone stacking, scheduled pressure, and bounded failure probes."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import json
import random
from collections import deque
from pathlib import Path

import torch

from rl.experiments.run_opponent_pilot import REPERTOIRE, ROOT, write_json
from tetris_ai import native_search
from tetris_ai.learning import board_health
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import VersusBoard, heuristic_choice
from tetris_ai.rules import PROFILES

MODELS = {
    'v4': REPERTOIRE/'v4_final.pth',
    'mixed105': ROOT/'logs/opponent-diversity-20261201-pilot/mixed/model_step105000.pth',
    'residual': ROOT/'logs/residual-context-20261202/training/model_final.pth',
}


def prepare(board, piece, pressure):
    # Packets appear before decision-making and retain normal arrival delay,
    # cancellation, clear blocking, insertion cap, and garbage-hole generation.
    if pressure and piece % 20 == 0:
        board.enqueue(pressure)


def advance(board, entry, rng):
    action, (_, sequence) = entry
    board.play_moves(action, move_seq=sequence, mode='realistic')
    board.clock += 1/board.placement_rate
    board.resolve_garbage(rng)
    if board.generated != board.sent+board.cancelled:
        raise AssertionError('Attack accounting mismatch')


def ranked(model, board, device):
    entries = list(board.get_next_states().items())
    values = model.batch_predict([value[0] for _, value in entries], device)
    order = sorted(range(len(entries)), key=values.__getitem__, reverse=True)
    return entries, order


def counterfactual(model, snapshot, pressure, device, horizon=100):
    piece, source, rng_state = snapshot
    entries, order = ranked(model, source, device)
    if not order:
        return []
    choices = order[:3]
    for style in ('balanced', 'defensive'):
        action = heuristic_choice(dict(entries), style)[0]
        index = next(i for i, entry in enumerate(entries) if entry[0] == action)
        if index not in choices:
            choices.append(index)
    results = []
    for index in choices:
        board = copy.deepcopy(source)
        rng = random.Random()
        rng.setstate(rng_state)
        sent, lines = board.sent, board.lines_cleared
        survived = 0
        for offset in range(horizon):
            if offset:
                prepare(board, piece+offset, pressure)
                next_entries, next_order = ranked(model, board, device)
                if not next_order:
                    break
                entry = next_entries[next_order[0]]
            else:
                entry = entries[index]
            advance(board, entry, rng)
            survived += 1
            if board.game_over:
                break
        results.append(dict(action=entries[index][0], original_choice=index==order[0],
            placements=survived, top_out=board.game_over, horizon=horizon,
            sent=board.sent-sent, lines=board.lines_cleared-lines,
            final_health=board_health(board.board[board.hidden_rows:])))
    return results


def run(output, episodes=20, cap=2000, device='cuda'):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'protocol.json').exists():
        raise ValueError('Diagnostic output already exists')
    write_json(output/'protocol.json', dict(models={k:str(v) for k,v in MODELS.items()},
        seeds=list(range(78000,78000+episodes)), cap=cap, profile='balanced',
        pressure_lines_every_20=[0,2,4], opponent_context='static empty, nominal 1 PPS',
        clock='normal advancing clock',
        caveats='Matched arrival schedules and RNG seeds; cancellation can change hole draws. '
                'Only balanced rules. Failure probes selected retrospectively; truncated outcomes are not Q targets.'))
    torch.set_num_threads(4)
    native_search.set_backend('auto')
    records, probes = [], []
    with torch.inference_mode():
        for name, path in MODELS.items():
            model = load_multiplayer_weights(path, device)
            for pressure in (0,2,4):
                probed = False
                for seed in range(78000,78000+episodes):
                    board = VersusBoard(PROFILES['balanced'], seed=seed,
                        recovery_weight=model.recovery_weight, observation_version=model.observation_version)
                    rng = random.Random(seed+100000)
                    snapshots, trace = deque(maxlen=6), []
                    for piece in range(1,cap+1):
                        prepare(board,piece,pressure)
                        if not probed and piece % 25 == 1:
                            snapshots.append((piece,copy.deepcopy(board),rng.getstate()))
                        entries, order = ranked(model,board,device)
                        if not order:
                            board.game_over=True
                            break
                        advance(board,entries[order[0]],rng)
                        if pressure==0 and (board.received or board.pending):
                            raise AssertionError('Unexpected pressure')
                        trace.append(dict(piece=piece, **board_health(board.board[board.hidden_rows:]),
                            generated=board.generated,sent=board.sent,cancelled=board.cancelled,
                            received=board.received,lines=board.lines_cleared))
                        if board.game_over:
                            break
                    stem=f'{name}_pressure{pressure}_seed{seed}'
                    write_json(output/(stem+'_trace.json'),trace)
                    record=dict(model=name,pressure=pressure,seed=seed,pieces=len(trace),
                        outcome='top_out' if board.game_over else 'capped',
                        sent=board.sent,generated=board.generated,cancelled=board.cancelled,
                        received=board.received,lines=board.lines_cleared,
                        mean_holes=sum(x['holes'] for x in trace)/max(1,len(trace)),
                        peak_holes=max((x['holes'] for x in trace),default=0),
                        final_health=board_health(board.board[board.hidden_rows:] ))
                    records.append(record)
                    if board.game_over and not probed and snapshots:
                        eligible=[s for s in snapshots if s[0]<=len(trace)-50]
                        snapshot=eligible[-1] if eligible else snapshots[0]
                        probes.append(dict(model=name,pressure=pressure,seed=seed,
                            original_top_out=len(trace),probe_piece=snapshot[0],
                            alternatives=counterfactual(model,snapshot,pressure,device)))
                        probed=True
                        write_json(output/'failure_probes.json',probes)
                    write_json(output/'results.json',dict(complete=False,games=records))
                    print(json.dumps(record),flush=True)
            del model
            if device=='cuda':
                torch.cuda.empty_cache()
    summary={}
    for name in MODELS:
        for pressure in (0,2,4):
            group=[g for g in records if g['model']==name and g['pressure']==pressure]
            summary[f'{name}/{pressure}']=dict(games=len(group),
                top_outs=sum(g['outcome']=='top_out' for g in group),
                caps=sum(g['outcome']=='capped' for g in group),
                mean_pieces=sum(g['pieces'] for g in group)/len(group),
                sent_per_piece=sum(g['sent'] for g in group)/max(1,sum(g['pieces'] for g in group)))
    write_json(output/'results.json',dict(complete=True,games=records,summary=summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--max-pieces',type=int,default=2000)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if args.episodes<=0 or args.max_pieces<=0:
        parser.error('Positive episode count and cap required')
    run(args.output,args.episodes,args.max_pieces,args.device)
