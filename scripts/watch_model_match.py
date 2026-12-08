"""Watch two saved CNN policies play a multiplayer Tetris match."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rules import PROFILES
from tetris_ai.tetris import PIECE_MASK, Tetris


CELL_SIZE = 28
PREVIEW_CELL = 12
MARGIN = 24
GAP = 44
SIDEBAR_WIDTH = 148
HEADER_HEIGHT = 92
FOOTER_HEIGHT = 104
PIECE_NAMES = ("I", "T", "L", "J", "Z", "S", "O")
PIECE_COLORS = (
    (255, 255, 0), (180, 0, 180), (0, 165, 255), (255, 0, 0),
    (0, 0, 255), (0, 255, 0), (0, 255, 255),
)


class CountedModel:
    def __init__(self, model):
        self.model = model
        self.moves = 0
        self.observation_version = model.observation_version
        self.recovery_weight = model.recovery_weight

    def parameters(self):
        return self.model.parameters()

    def batch_predict(self, states, device):
        self.moves += 1
        return self.model.batch_predict(states, device)


def draw_piece(image, piece, x, y):
    if piece < 0:
        cv2.putText(image, "Empty", (x, y + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (185, 185, 185), 1, cv2.LINE_AA)
        return
    color = PIECE_COLORS[piece]
    for row, values in enumerate(PIECE_MASK[piece]):
        for column, filled in enumerate(values):
            if filled:
                left = x + column * PREVIEW_CELL
                top = y + row * PREVIEW_CELL
                cv2.rectangle(image, (left, top),
                              (left + PREVIEW_CELL - 2, top + PREVIEW_CELL - 2),
                              color, -1)


def incoming_eta(board):
    if not board.pending:
        return "ETA: none"
    turns = min(max(0, int(np.ceil((packet.due - board.clock) * board.placement_rate)))
                for packet in board.pending)
    return f"ETA: {turns} placement(s)"


def render_sidebar(image, board, x, y):
    cv2.putText(image, "HOLD", (x + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (235, 235, 235), 1, cv2.LINE_AA)
    draw_piece(image, board.held_piece, x + 8, y + 30)
    hold_status = "Used" if board.hold_used else "Ready"
    cv2.putText(image, hold_status, (x + 68, y + 58), cv2.FONT_HERSHEY_SIMPLEX,
                .4, (190, 190, 190), 1, cv2.LINE_AA)

    next_y = y + 106
    cv2.putText(image, "NEXT", (x + 8, next_y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (235, 235, 235), 1, cv2.LINE_AA)
    for index, piece in enumerate(board.queue):
        draw_piece(image, piece, x + 8, next_y + 23 + index * 52)

    garbage_y = y + 390
    pending = sum(packet.lines for packet in board.pending)
    cv2.putText(image, f"INCOMING {pending}", (x + 8, garbage_y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (100, 150, 255), 1, cv2.LINE_AA)
    bar_x, bar_y, bar_width, bar_height = x + 8, garbage_y + 26, SIDEBAR_WIDTH - 18, 14
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                  (190, 190, 190), 1)
    fill_width = int((bar_width - 2) * min(1., pending / 22))
    if fill_width:
        cv2.rectangle(image, (bar_x + 1, bar_y + 1),
                      (bar_x + fill_width, bar_y + bar_height - 1), (70, 70, 235), -1)
    cv2.putText(image, incoming_eta(board), (x + 8, garbage_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX, .38, (205, 205, 205), 1, cv2.LINE_AA)
    cv2.putText(image, f"Packets: {len(board.pending)}", (x + 8, garbage_y + 82),
                cv2.FONT_HERSHEY_SIMPLEX, .38, (205, 205, 205), 1, cv2.LINE_AA)


def compose_match_frame(env, first_name, second_name, seed):
    board_width = Tetris.BOARD_WIDTH * CELL_SIZE
    board_height = (env.player.BOARD_HEIGHT - env.player.hidden_rows) * CELL_SIZE
    panel_width = SIDEBAR_WIDTH + board_width
    first_board_x = MARGIN + SIDEBAR_WIDTH
    second_panel_x = MARGIN + panel_width + GAP
    second_board_x = second_panel_x
    second_sidebar_x = second_board_x + board_width
    width = MARGIN * 2 + panel_width * 2 + GAP
    height = HEADER_HEIGHT + board_height + FOOTER_HEIGHT
    image = np.full((height, width, 3), (32, 32, 32), dtype=np.uint8)
    palette = np.asarray([Tetris.COLORS[i] for i in range(len(Tetris.COLORS))],
                         dtype=np.uint8)[:, ::-1]

    for board_x, sidebar_x, board, name in (
        (first_board_x, MARGIN, env.player, first_name),
        (second_board_x, second_sidebar_x, env.enemy, second_name),
    ):
        cv2.putText(image, name, (board_x, 25), cv2.FONT_HERSHEY_SIMPLEX, .58,
                    (245, 245, 245), 1, cv2.LINE_AA)
        piece_name = PIECE_NAMES[board.current_piece]
        cv2.putText(image, f"ACTIVE: {piece_name}  Rotation: {board.current_rotation}",
                    (board_x, 50), cv2.FONT_HERSHEY_SIMPLEX, .44,
                    (205, 205, 205), 1, cv2.LINE_AA)

        cells = np.asarray(board._get_complete_board(), dtype=np.uint8)[board.hidden_rows:]
        rendered = cv2.resize(palette[cells], (board_width, board_height),
                              interpolation=cv2.INTER_NEAREST)
        y = HEADER_HEIGHT
        image[y:y + board_height, board_x:board_x + board_width] = rendered
        for column in range(Tetris.BOARD_WIDTH + 1):
            line_x = board_x + column * CELL_SIZE
            cv2.line(image, (line_x, y), (line_x, y + board_height), (75, 75, 75), 1)
        for row in range(board_height // CELL_SIZE + 1):
            line_y = y + row * CELL_SIZE
            cv2.line(image, (board_x, line_y), (board_x + board_width, line_y), (75, 75, 75), 1)
        render_sidebar(image, board, sidebar_x, y)

        footer_y = HEADER_HEIGHT + board_height + 22
        combo = str(board.combo + 1) if board.combo >= 0 else "-"
        b2b = "Active" if board.back_to_back else "-"
        first_stats = f"Score {board.score}   Lines {board.lines_cleared}   Combo {combo}   B2B {b2b}"
        second_stats = (f"Sent {board.sent}   Cancelled {board.cancelled}   "
                        f"Received {board.received}   Last attack {board.last_attack}")
        cv2.putText(image, first_stats, (board_x, footer_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .39, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(image, second_stats, (board_x, footer_y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .39, (225, 225, 225), 1, cv2.LINE_AA)

    status = env.outcome.upper() if env.outcome else "LIVE"
    match_info = (f"{env.profile.upper()}  Seed {seed}  "
                  f"Placements {env.pieces}  Clock {env.clock:.1f}  {status}")
    cv2.putText(image, match_info, (MARGIN, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (205, 205, 205), 1, cv2.LINE_AA)
    cv2.putText(image, "Q / Esc: stop", (width - 150, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (205, 205, 205), 1, cv2.LINE_AA)
    return image


def render_match(env, first_name, second_name, seed, delay_ms):
    image = compose_match_frame(env, first_name, second_name, seed)
    window = "Tetris model match"
    cv2.imshow(window, image)
    key = cv2.waitKey(delay_ms) & 0xFF
    return key in (ord("q"), 27)


def main(args):
    if args.max_pieces <= 0 or args.delay_ms < 0 or args.threads <= 0:
        raise ValueError("max-pieces and threads must be positive; delay-ms cannot be negative")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    first = load_multiplayer_weights(args.first, device).eval().requires_grad_(False)
    second = load_multiplayer_weights(args.second, device).eval().requires_grad_(False)
    if first.observation_version != second.observation_version:
        raise ValueError("The two models must use the same observation version")

    first_name = args.first_name or Path(args.first).parent.name
    second_name = args.second_name or Path(args.second).parent.name
    env = BattleMatch(
        profile=args.profile,
        opponent="balanced",
        seed=args.seed,
        max_pieces=args.max_pieces,
        player_pps=1.,
        recovery_weight=first.recovery_weight,
        observation_version=first.observation_version,
    )
    second_policy = CountedModel(second)
    env.set_opponent_model(second_policy)

    print(f"Match: {first_name} vs {second_name}; profile={args.profile}, seed={args.seed}", flush=True)
    stopped = False
    try:
        if args.headless:
            compose_match_frame(env, first_name, second_name, args.seed)
        else:
            stopped = render_match(env, first_name, second_name, args.seed, args.delay_ms)
        with torch.inference_mode():
            while env.outcome is None and not stopped:
                entries = list(env.get_next_states().items())
                if not entries:
                    raise RuntimeError("The first model has no legal placement before a match outcome")
                states = [state for _, (state, _) in entries]
                values = first.batch_predict(states, device)
                index = max(range(len(values)), key=values.__getitem__)
                action, (_, sequence) = entries[index]
                env.step(action, sequence, mode="realistic", opponent_model=second_policy)
                if not args.headless:
                    stopped = render_match(env, first_name, second_name, args.seed, args.delay_ms)
    finally:
        if not args.headless:
            cv2.destroyAllWindows()

    if stopped:
        print(f"Stopped by user after {env.pieces} first-model placements.", flush=True)
    else:
        winner = (first_name if env.outcome == "win" else
                  second_name if env.outcome == "loss" else env.outcome)
        print(f"Result: {winner} ({env.outcome}); cap={args.max_pieces}", flush=True)
    print(f"{first_name}: pieces={env.pieces}, sent={env.player.sent}, "
          f"cancelled={env.player.cancelled}, received={env.player.received}", flush=True)
    print(f"{second_name}: placements={second_policy.moves}, sent={env.enemy.sent}, "
          f"cancelled={env.enemy.cancelled}, received={env.enemy.received}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path, help="Weight file for the left/player board")
    parser.add_argument("--second", required=True, type=Path, help="Weight file for the right/opponent board")
    parser.add_argument("--first-name", help="Display name for the first model")
    parser.add_argument("--second-name", help="Display name for the second model")
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--seed", type=int, default=117500)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--delay-ms", type=int, default=100, help="Display delay after each placement")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    main(parser.parse_args())
