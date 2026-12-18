"""One capped, unassisted stacking diagnostic; no opponent or incoming garbage."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import random
import time
from pathlib import Path

import torch

from tetris_ai import native_search
from tetris_ai.learning import board_health
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.rules import PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--seed', type=int, default=77000)
    parser.add_argument('--max-pieces', type=int, default=2000)
    parser.add_argument('--profile', choices=PROFILES, default='balanced')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--search-backend', choices=['auto', 'native', 'python'], default='auto')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--output', required=True, help='New diagnostic directory')
    args = parser.parse_args()
    if args.max_pieces <= 0 or args.threads <= 0:
        parser.error('Cap and threads must be positive')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.json').write_text(json.dumps(vars(args), indent=2))
    torch.set_num_threads(args.threads)
    native_search.set_backend(args.search_backend)
    model = load_multiplayer_weights(args.model, args.device)
    board = VersusBoard(PROFILES[args.profile], seed=args.seed,
                        recovery_weight=model.recovery_weight,
                        observation_version=model.observation_version)
    # Keep the encoder and clock unchanged. Static empty opponent context uses
    # the ordinary 1 PPS rate; no opponent exists or can terminate this game.
    rng = random.Random(args.seed)
    history = []
    started = time.perf_counter()
    outcome = 'capped'
    try:
        with torch.inference_mode(), (output/'trajectory.jsonl').open('w') as trace:
            for piece in range(1, args.max_pieces+1):
                entries = list(board.get_next_states().items())
                if not entries:
                    outcome = 'top_out'
                    break
                values = model.batch_predict([v[0] for _, v in entries], args.device)
                action, (_, sequence) = entries[max(range(len(values)), key=values.__getitem__)]
                board.play_moves(action, move_seq=sequence, mode='realistic', render=args.render)
                board.clock += 1/board.placement_rate
                board.resolve_garbage(rng)
                assert not board.pending and board.received == board.cancelled == 0
                assert board.generated == board.sent
                row = dict(piece=piece, **board_health(board.board[board.hidden_rows:]),
                           lines=board.lines_cleared, generated=board.generated,
                           action=list(action), sequence=list(sequence))
                history.append(row)
                trace.write(json.dumps(row)+'\n')
                trace.flush()
                if piece % 100 == 0 or board.game_over:
                    print(json.dumps(row), flush=True)
                if board.game_over:
                    outcome = 'top_out'
                    break
        windows = []
        for start in range(0, len(history), 250):
            rows = history[start:start+250]
            previous = history[start-1] if start else dict(lines=0, generated=0)
            windows.append(dict(first_piece=start+1, last_piece=start+len(rows),
                mean_holes=sum(r['holes'] for r in rows)/len(rows),
                mean_height=sum(r['height'] for r in rows)/len(rows),
                peak_height=max(r['height'] for r in rows),
                lines=rows[-1]['lines']-previous['lines'],
                generated=rows[-1]['generated']-previous['generated']))
        result = dict(status='complete', outcome=outcome, pieces=len(history),
                      lines=board.lines_cleared, generated=board.generated,
                      attack_per_piece=board.generated/max(1, len(history)),
                      received=board.received, seconds=time.perf_counter()-started,
                      final_health=board_health(board.board[board.hidden_rows:]),
                      windows=windows,
                      limitation='One seed, static empty opponent, no pressure; a cap does not prove indefinite survival.')
        (output/'results.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        (output/'error.json').write_text(json.dumps(dict(error=repr(error))))
        raise


if __name__ == '__main__':
    main()
