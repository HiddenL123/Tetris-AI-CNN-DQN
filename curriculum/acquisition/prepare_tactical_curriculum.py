"""Generate engine-certified tactical examples; no learning or checkpoint writes.
Run from repo root: python -m curriculum.acquisition.prepare_tactical_curriculum --output <new.json>
Synthetic boards are explicitly marked: legal solution playback is certified, not
an asserted legal history for the initial occupancy. Queues come from real bags.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import json
from pathlib import Path

PIECES = {'I': 0, 'T': 1, 'L': 2, 'J': 3}


def make_board(board, family, x, side=1, completion=False):
    """x is the empty well or center of the T; side selects overhang direction."""
    grid = [[0] * 10 for _ in range(board.BOARD_HEIGHT)]
    if family == 'tetris':
        for row in grid[-4:]:
            row[:] = [int(c != x) for c in range(10)]
    else:
        grid[-1] = [int(c != x) for c in range(10)]
        grid[-2] = [int(abs(c-x) > 1) for c in range(10)]
        if not completion:
            # J/L roof: three cells span from the outer stack to the cavity edge.
            for c in (x+side, x+2*side, x+3*side):
                grid[-3][c] = 1
            grid[-4][x+3*side] = 1
    board.board = grid
    if not board.is_valid_position(board._get_rotated_piece(board.current_rotation), board.current_pos):
        raise ValueError('Spawn blocked')
    return board


def snapshot(b):
    return dict(board=[list(r) for r in b.board], current_piece=b.current_piece,
                queue=list(b.queue), held_piece=b.held_piece, hold_used=b.hold_used,
                combo=b.combo, back_to_back=b.back_to_back)


def matching_moves(board, predicate):
    """Use engine's candidate states and verify selected paths with realistic playback."""
    for action, (state, sequence) in board.get_next_states().items():
        # Predicate on candidate metadata avoids replaying clearly irrelevant moves.
        if not predicate(state):
            continue
        trial = copy.deepcopy(board)
        trial.play_moves(action, mode='realistic', move_seq=sequence)
        if trial.game_over:
            continue
        if trial.board[trial.hidden_rows:] != state[0].tolist():
            raise RuntimeError('Candidate board differs from movement playback')
        yield trial, dict(position=list(action[0]), rotation=action[1], hold=bool(action[2]),
                          last_move=action[3], sequence=list(sequence), lines=trial.last_lines,
                          spin=trial.last_spin, generated=trial.last_attack)


def finishes(board, family):
    piece = PIECES['I' if family == 'tetris' else 'T']
    lines = 4 if family == 'tetris' else 2
    for trial, move in matching_moves(board, lambda s: int(s[1][8]) == lines and int(s[2][3]) == piece):
        if move['lines'] == lines and (family == 'tetris' or move['spin'] == 'T Full'):
            yield move


def example(seed, profile, family, x, side, completion):
    from tetris_ai.multiplayer import VersusBoard
    from tetris_ai.rules import PROFILES
    board = VersusBoard(PROFILES[profile], seed=seed, recovery_weight=1., observation_version=4)
    target = PIECES['I' if family == 'tetris' else 'T']
    if completion:
        # Left roof uses J, right roof uses L. Do not manufacture piece queues.
        prep = PIECES['J' if side == -1 else 'L']
        if board.current_piece != prep or board.queue[0] != target:
            return None
    elif board.current_piece != target:
        return None
    make_board(board, family, x, side, completion)
    start = snapshot(board)
    solutions = []
    if completion:
        expected = make_board(copy.deepcopy(board), family, x, side, False).board
        for trial, move in matching_moves(board, lambda s: int(s[1][8]) == 0 and int(s[2][3]) == prep):
            if trial.board != expected:
                continue
            for finish in finishes(trial, family):
                solutions.append([move, finish])
    else:
        solutions = [[move] for move in finishes(board, family)]
    if not solutions:
        return None
    return dict(family=family, level=2 if completion else 1, profile=profile, seed=seed,
                x=x, side=side, synthetic_initial_board=True, initial=start,
                solutions=solutions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-group', type=int, default=20)
    p.add_argument('--seed', type=int, default=120000)
    p.add_argument('--max-seed-scan', type=int, default=5000)
    p.add_argument('--backend', choices=['auto', 'native', 'python'], default='auto')
    args = p.parse_args()
    if args.per_group < 1 or args.max_seed_scan < 1:
        p.error('positive counts required')
    if args.output.exists():
        raise FileExistsError(args.output)
    from tetris_ai import native_search
    native_search.set_backend(args.backend)
    examples, counts = [], {}
    groups = [('tetris', False), ('tsd', False), ('tsd', True)]
    for i, (family, completion) in enumerate(groups):
        for j, profile in enumerate(('balanced', 'combo', 'pressure')):
            label = f'{family}/level{2 if completion else 1}/{profile}'
            count = 0
            base = args.seed + (i*3+j)*args.max_seed_scan
            for offset in range(args.max_seed_scan):
                seed = base + offset
                side = -1 if offset % 2 else 1
                x = (3+offset%4) if family == 'tsd' else offset%10
                item = example(seed, profile, family, x, side, completion)
                if item is not None:
                    examples.append(item)
                    count += 1
                if count == args.per_group:
                    break
            counts[label] = count
            print(label, count, flush=True)
            if count != args.per_group:
                raise RuntimeError(f'Insufficient certified examples for {label}; no dataset published')
    payload = dict(schema_version=1, seed=args.seed, counts=counts,
                   caveat='Synthetic starting occupancy; solution sequences verified by actual movement and clear classification. Not proof of reachable starting history or opponent-pressure success.',
                   examples=examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'Wrote {len(examples)} examples to {args.output}')


if __name__ == '__main__':
    main()
