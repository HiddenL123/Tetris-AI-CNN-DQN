"""Watch two saved CNN policies play a multiplayer Tetris match."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluation.run_ladder import PlannedSeat, frozen_mcts_options

from tetris_ai.model import load_multiplayer_weights
from tetris_ai import native_search
from tetris_ai.bag_search import PublicBagTracker, choose
from tetris_ai.multiplayer import BattleMatch, VersusBoard
from tetris_ai.rules import PROFILES
from tetris_ai.clear_counts import ClearCounts
from tetris_ai.tetris import PIECE_MASK, Tetris, TETROMINOS


CELL_SIZE = 28
PREVIEW_CELL = 12
MARGIN = 24
GAP = 44
SIDEBAR_WIDTH = 148
HEADER_HEIGHT = 92
FOOTER_HEIGHT = 170
PIECE_NAMES = ("I", "T", "L", "J", "Z", "S", "O")
PIECE_COLORS = (
    (255, 255, 0), (180, 0, 180), (0, 165, 255), (255, 0, 0),
    (0, 0, 255), (0, 255, 0), (0, 255, 255),
)
GARBAGE_COLOR = (135, 135, 135)


class ColoredBoard(VersusBoard):
    """Viewer-only cell provenance; occupancy/rules/observations stay unchanged."""

    def reset(self):
        result=super().reset()
        self.cell_colors=np.where(np.asarray(self.board)==self.MAP_BLOCK,8,0).astype(np.uint8)
        self.clear_counts=ClearCounts()
        return result

    def play_moves(self,action,render=False,mode='fast',move_seq=None):
        animate=getattr(self,'placement_animation',None)
        if animate is not None:animate(self,action,list(move_seq or [' ']))
        return super().play_moves(action,render=render,mode=mode,move_seq=move_seq)

    def _new_round(self, piece_fall=False, scoring=True):
        colors = getattr(self, 'cell_colors', None)
        if piece_fall and colors is not None:
            colors = colors.copy()
            placed = np.asarray(self.board).copy()
            for dx, dy in TETROMINOS[self.current_piece][self.current_rotation]:
                x, y = self.current_pos[0]+dx, self.current_pos[1]+dy
                colors[y, x] = self.current_piece+1
                placed[y, x] = 1
            keep = ~np.all(placed == self.MAP_BLOCK, axis=1)
            remaining = colors[keep]
            colors = np.concatenate((np.zeros((len(colors)-len(remaining),10),dtype=np.uint8),remaining))
        result = super()._new_round(piece_fall, scoring)
        if piece_fall and colors is not None:
            self.cell_colors = colors
        if piece_fall and hasattr(self,'clear_counts'):
            self.clear_counts.record(self.last_lines,self.last_spin)
        return result

    def resolve_garbage(self, rng):
        result = super().resolve_garbage(rng)
        received = min(self.last_received, self.BOARD_HEIGHT)
        if received:
            garbage = np.where(np.asarray(self.board[-received:]) == self.MAP_BLOCK,8,0).astype(np.uint8)
            self.cell_colors = np.concatenate((self.cell_colors[received:],garbage))
        return result


def track_colors(board):
    board.__class__ = ColoredBoard
    # Any cells already present when viewing starts have unknown provenance.
    board.cell_colors = np.where(np.asarray(board.board)==board.MAP_BLOCK,8,0).astype(np.uint8)
    board.clear_counts = ClearCounts()


def board_pixels(board):
    palette = np.asarray([(24,24,24),*PIECE_COLORS,GARBAGE_COLOR],dtype=np.uint8)
    occupied = np.asarray(board.board)==board.MAP_BLOCK
    colors = getattr(board,'cell_colors',np.where(occupied,8,0)).copy()
    colors[~occupied]=0
    colors[occupied & (colors==0)]=8
    for dx,dy in TETROMINOS[board.current_piece][board.current_rotation]:
        x,y=board.current_pos[0]+dx,board.current_pos[1]+dy
        if 0<=x<10 and 0<=y<board.BOARD_HEIGHT and not occupied[y,x]:
            colors[y,x]=board.current_piece+1
    return palette[colors[board.hidden_rows:]]


def playback_control(key,autoplay):
    """Returns mode, permission for one simulation turn, and stop request."""
    if key in (ord('q'),27):return autoplay,False,True
    if key==ord(' '):return not autoplay,False,False
    if key in (ord('n'),ord('N')):return False,True,False
    return autoplay,autoplay,False


def animate_placement(board,action,sequence,show):
    """Play the legal path on a display copy; simulation advances only afterward."""
    preview=copy.deepcopy(board)
    if action is not None and action[2]:
        preview.hold_piece()
        if not show(preview) or preview.game_over:return
    for key in sequence:
        if key==' ':
            while preview.is_valid_position(preview._get_rotated_piece(preview.current_rotation),
                                            [preview.current_pos[0],preview.current_pos[1]+1]):
                preview.move_down(1)
                if not show(preview):return
            preview.hard_drop(list(preview.current_pos),preview.current_rotation)
            show(preview)
            return
        movement={'a':([-1,0],0),'d':([1,0],0),'s':([0,1],0),'q':([0,0],-90),'e':([0,0],90)}
        if not preview.move(*movement[key]):raise RuntimeError('Invalid animation path')
        if not show(preview):return


class ViewerStopped(Exception):
    pass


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


def compose_match_frame(env, first_name, second_name, seed, autoplay=True, animate=False):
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

        rendered = cv2.resize(board_pixels(board), (board_width, board_height),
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
        counts=getattr(board,'clear_counts',None)
        if counts is not None:
            for index,line in enumerate(counts.display_lines()):
                cv2.putText(image,line,(board_x,footer_y+46+index*19),cv2.FONT_HERSHEY_SIMPLEX,
                            .37,(225,225,225),1,cv2.LINE_AA)

    status = env.outcome.upper() if env.outcome else "LIVE"
    match_info = (f"{env.profile.upper()}  Seed {seed}  "
                  f"Placements {env.pieces}  Clock {env.clock:.1f}  {status}")
    cv2.putText(image, match_info, (MARGIN, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (205, 205, 205), 1, cv2.LINE_AA)
    controls = f"{'AUTO' if autoplay else 'PAUSED'} | Space: toggle | N: step | A: animation {'ON' if animate else 'OFF'} | Q/Esc: stop"
    cv2.putText(image, controls, (MARGIN, height - 35),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (205, 205, 205), 1, cv2.LINE_AA)
    return image


def render_match(env, first_name, second_name, seed, delay_ms, autoplay=True, animate=False):
    image = compose_match_frame(env, first_name, second_name, seed, autoplay,animate)
    window = "Tetris model match"
    cv2.imshow(window, image)
    key = cv2.waitKey(max(1,delay_ms) if autoplay else 30) & 0xFF
    if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:return 27
    return key


def beam_move(board, entries, model, tracker, device, turn, depth, width, roots, scenarios):
    # The planner deep-copies this board. Never animate hypothetical placements.
    simulation = copy.copy(board)
    simulation.placement_animation = None
    index, _ = choose(simulation, entries, model, tracker, device, depth, width,
                      roots, scenarios, seed=123000+turn*100)
    return index


class ViewerMCTS:
    """Independent public preview tracking for either seat."""
    def __init__(self,board,model,device,args):
        self.tracker=PublicBagTracker(board.current_piece,board.queue)
        self.model=model;self.device=device;self.args=args
        self.moves=0;self.draws=None
        from tetris_ai.mcts_search import EvaluationCache
        self.cache=EvaluationCache(128) if native_search.v13_enabled('persistent') else None

    def choose(self,board,candidates):
        if self.draws is not None:self.tracker.advance(board.queue,self.draws)
        # Strip viewer-only state and animation hooks from hypothetical boards.
        simulation=copy.copy(board)
        simulation.__class__=VersusBoard
        for attr in ('placement_animation','cell_colors','clear_counts'):
            simulation.__dict__.pop(attr,None)
        entries=list(candidates.items())
        i,report=choose(simulation,entries,self.model,self.tracker,self.device,
                         depth=self.args.search_depth,root_width=self.args.root_width,
                         scenarios=self.args.scenarios,method='mcts',simulations=self.args.simulations,
                         batch_size=self.args.batch_size,seed=123000+self.moves*100,
                         time_limit_ms=self.args.search_budget_ms,cache=self.cache)
        action=entries[i][0]
        self.draws=1+int(action[2] and board.held_piece==-1)
        self.moves+=1
        print(f'MCTS placement {self.moves}: {report["completed_rollouts"]} rollouts, {report["elapsed_ms"]:.1f} ms'
              f' | candidates {report["candidate_ms"]:.1f} | inference {report["inference_ms"]:.1f}'
              f' | sim {report["simulation_ms"]:.1f} | cache {report["cache_ms"]:.1f}'
              f' | evals {report["evaluated_candidates"]} | pathless {report["pathless_candidates"]}'
              f' | geometry hits {report["geometry_cache_hits"]}'
              f' | Q hits {report["sample_hits"]+report["frontier_duplicates"]}'
              f' | graph hits {report["graph_hits"]} | expansion hits {report["expansion_hits"]}'
              f' | reroot matches {report.get("reroot_matches",0)} | reused nodes {report.get("reroot_nodes",0)}'
              f' | retained nodes {report.get("retained_nodes",0)}',flush=True)
        return action


def main(args):
    if args.max_pieces <= 0 or args.delay_ms < 0 or args.threads <= 0 or args.move_delay_ms<1:
        raise ValueError("max-pieces and threads must be positive; delay-ms cannot be negative")

    if getattr(args,'engine',None) is not None:native_search.set_engine(args.engine)
    native_search.configure_v12(precision=getattr(args,'mcts_precision',None))
    if getattr(args,'engine',None)=='fast':native_search.set_backend('native')
    print('ENGINE',native_search.engine_config(),flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    first = load_multiplayer_weights(args.first, device).eval().requires_grad_(False)
    second = load_multiplayer_weights(args.second, device).eval().requires_grad_(False)
    if first.observation_version != second.observation_version:
        raise ValueError("The two models must use the same observation version")

    first_name = args.first_name or Path(args.first).parent.name
    second_name = args.second_name or Path(args.second).parent.name
    depth = getattr(args, 'beam_depth', 0)
    first_mcts=getattr(args,'first_search','greedy')=='mcts'
    second_mcts=getattr(args,'second_search','greedy')=='mcts'
    if depth and first_mcts:raise ValueError('Choose beam or MCTS for the first seat, not both')
    if first_mcts:first_name=args.first_name or f"MCTS {Path(args.first).parent.name}"
    if second_mcts:second_name=args.second_name or f"MCTS {Path(args.second).parent.name}"
    if depth:
        if min(args.beam_width, args.root_width, args.scenarios) < 1:
            raise ValueError("Beam widths and scenario count must be positive")
        first_name = args.first_name or f"Beam D{depth}"
        if not second_mcts:second_name = args.second_name or f"Greedy {second_name}"
    env = BattleMatch(
        profile=args.profile,
        opponent="balanced",
        seed=args.seed,
        max_pieces=args.max_pieces,
        player_pps=1.,
        recovery_weight=first.recovery_weight,
        observation_version=first.observation_version,
    )
    first_policy = None
    if getattr(args, 'mcts_both', False):
        first_policy = ViewerMCTS(first, env.player, frozen_mcts_options())
        second_policy = ViewerMCTS(second, env.enemy, frozen_mcts_options())
        first_name = args.first_name or f"Left MCTS {first_name}"
        second_name = args.second_name or f"Right MCTS {second_name}"
    else:
        second_policy = CountedModel(second)
    env.set_opponent_model(second_policy)
    track_colors(env.player)
    track_colors(env.enemy)
    tracker = PublicBagTracker(env.player.current_piece, env.player.queue) if depth else None
    left=ViewerMCTS(env.player,first,device,args) if first_mcts else None
    right=ViewerMCTS(env.enemy,second,device,args) if second_mcts else None

    print(f"Match: {first_name} vs {second_name}; profile={args.profile}, seed={args.seed}", flush=True)
    stopped = False
    autoplay = not args.start_paused
    animate=args.animate and not args.headless
    def placement_animation(board,action,sequence):
        nonlocal autoplay,animate
        if not animate:return
        side='player' if board is env.player else 'enemy'
        def show(preview):
            nonlocal autoplay,animate
            original=getattr(env,side)
            try:
                setattr(env,side,preview)
                # Finish the current turn when stepping; Space changes the mode
                # for the next turn, while Q/Escape exits immediately.
                key=render_match(env,first_name,second_name,args.seed,args.move_delay_ms,True,animate)
            finally:setattr(env,side,original)
            if key in (ord('q'),27):raise ViewerStopped()
            if key in (ord('a'),ord('A')):animate=not animate
            if key==ord(' '):autoplay=not autoplay
            if key in (ord('n'),ord('N')):autoplay=False
            return animate
        animate_placement(board,action,sequence,show)
    env.player.placement_animation=placement_animation
    env.enemy.placement_animation=placement_animation
    try:
        if args.headless:
            compose_match_frame(env, first_name, second_name, args.seed)
        with torch.inference_mode():
            while env.outcome is None and not stopped:
                if not args.headless:
                    key = render_match(env,first_name,second_name,args.seed,args.delay_ms,autoplay,animate)
                    if key in (ord('a'),ord('A')):
                        animate=not animate
                        continue
                    autoplay,advance,stopped = playback_control(key,autoplay)
                    if stopped or not advance:continue
                entries = list(env.get_next_states().items())
                if not entries:
                    raise RuntimeError("The first model has no legal placement before a match outcome")
                if left is not None:
                    selected=left.choose(env.player,dict(entries))
                    index=next(i for i,(action,_) in enumerate(entries) if action==selected)
                elif tracker:
                    index = beam_move(env.player, entries, first, tracker, device, env.pieces,
                                      depth, args.beam_width, args.root_width, args.scenarios)
                else:
                    states = [state for _, (state, _) in entries]
                    values = first.batch_predict(states, device)
                    index = max(range(len(values)), key=values.__getitem__)
                action, (_, sequence) = entries[index]
                if tracker:
                    draws = 1 + int(action[2] and env.player.held_piece == -1)
                env.step(action, sequence, mode="realistic", opponent_model=second_policy,
                         opponent_chooser=right.choose if right is not None else None)
                if tracker and env.outcome is None:
                    tracker.advance(env.player.queue, draws)
            if not args.headless and env.outcome is not None:
                print('Match finished. Press Q/Escape or close the window.',flush=True)
                while render_match(env,first_name,second_name,args.seed,30,False) not in (ord('q'),27):pass
    except ViewerStopped:
        stopped=True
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
    print(f"{second_name}: placements={right.moves if right is not None else second_policy.moves}, sent={env.enemy.sent}, "
          f"cancelled={env.enemy.cancelled}, received={env.enemy.received}", flush=True)
    for name,board in ((first_name,env.player),(second_name,env.enemy)):
        print(f"{name} clear counts{' (partial match)' if stopped else ''}:",flush=True)
        for line in board.clear_counts.display_lines():print('  '+line,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path, help="Weight file for the left/player board")
    parser.add_argument("--second", required=True, type=Path, help="Weight file for the right/opponent board")
    parser.add_argument("--first-name", help="Display name for the first model")
    parser.add_argument("--second-name", help="Display name for the second model")
    parser.add_argument("--engine",choices=("fast","reference"))
    parser.add_argument("--mcts-precision",choices=("fp32","fp16"),help="FP16 uses CUDA autocast; default FP32")
    parser.add_argument("--first-search",choices=("greedy","mcts"),default="greedy")
    parser.add_argument("--second-search",choices=("greedy","mcts"),default="greedy")
    parser.add_argument("--search-depth",type=int,choices=range(1,15),default=7)
    parser.add_argument("--simulations",type=int,default=4)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--search-budget-ms",type=float,default=None)
    parser.add_argument("--beam-depth", type=int, choices=range(1,15), default=0,
                        help="Enable opponent-blind beam search on the left only (default greedy)")
    parser.add_argument("--beam-width", type=int, default=2, help="Beam width per root (default 2)")
    parser.add_argument("--root-width", type=int, default=3, help="Initial moves to compare (default 3)")
    parser.add_argument("--scenarios", type=int, default=1, help="Sampled futures per root (default 1)")
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--seed", type=int, default=117500)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--delay-ms", type=int, default=100, help="Display delay after each placement")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--start-paused", action="store_true", help="Start in single-step mode; Space toggles autoplay, N advances one player turn and opponent response(s)")
    parser.add_argument('--animate',action='store_true',help='Show movements, rotations, hold and drop for both models; A toggles live')
    parser.add_argument('--move-delay-ms',type=int,default=35,help='Delay per animation movement/drop row (default35ms); display only')
    main(parser.parse_args())
