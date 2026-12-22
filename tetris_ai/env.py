import copy
import random
import numpy as np
from .tetris import Tetris, TETROMINOS
from typing import Tuple, Dict
import itertools
from collections import deque
from . import native_search

class DQNEnv(Tetris):
    """Shared board helpers; historical class name retained for checkpoints."""

    def reset(self):
        super().reset()
        return self._get_board_props(self.board, (-1, -1, -1, -1, 0))


    def _height(self, board):
        """Sum and maximum height of the board"""
        sum_height = 0
        max_height = 0
        min_height = self.BOARD_HEIGHT

        for col in zip(*board):
            tail = itertools.dropwhile(lambda x: x != Tetris.MAP_BLOCK, col)
            height = len([x for x in tail])

            sum_height += height
            max_height = max(height, max_height)
            min_height = min(height, min_height)

        return sum_height, max_height, min_height


class intEnv(DQNEnv):
    MAX_DEPTH = 20

    def _get_future_props(self):
        return None

    def _valid_origins(self, piece_id):
        """All collision-free origins on this board, computed once per rotation.

        Shifted NumPy slices test each piece cell against the board in bulk.
        Origins may be negative when the shape has an empty top/left margin,
        just as in is_valid_position. No cache survives a search/board change.
        """
        filled = np.asarray(self.board) == self.MAP_BLOCK
        height, width = filled.shape
        origins = {}
        for rotation, piece in TETROMINOS[piece_id].items():
            min_x = min(x for x, _ in piece)
            max_x = max(x for x, _ in piece)
            min_y = min(y for _, y in piece)
            max_y = max(y for _, y in piece)
            rows, cols = height - (max_y - min_y), width - (max_x - min_x)
            valid = np.ones((rows, cols), dtype=bool)
            for x, y in piece:
                x, y = x - min_x, y - min_y
                valid &= ~filled[y:y + rows, x:x + cols]
            ys, xs = np.nonzero(valid)
            origins[rotation] = set(zip((xs - min_x).tolist(), (ys - min_y).tolist()))
        return origins

    def get_next_states(self, future_props=None, *, allow_soft_drop=True, search_only=False) -> Dict[Tuple[Tuple[int, int], int], Tuple]:
        """Legacy BFS by default; optional lateral/rotation then hard-drop search.

        Restricted search evaluates a hard drop from every reachable pose instead
        of filtering the first path found by the unrestricted search. It shares
        the collision tables, kicks, depth cap and candidate feature encoder.
        """
        if future_props is None:
            future_props = self._get_future_props()
        # Search-only entries never escape hypothetical MCTS branches.
        # Root, viewer, training replay and GUI candidates retain witnesses.
        if search_only and native_search.v12_enabled('paths'):
            placements=(native_search.enumerate_placements(self,with_paths=False) if allow_soft_drop
                        else native_search.enumerate_restricted(self,with_paths=False))
        else:
            placements=(native_search.enumerate_placements(self) if allow_soft_drop
                        else native_search.enumerate_restricted(self))
        if placements is not None and search_only and native_search.v12_enabled('dedup'):
            placements=native_search.deduplicate_landings(self,placements)
        if placements is not None:
            states = {}
            piece_id = self.current_piece
            garbage = self.garbage_queue[0] if self.garbage_queue else 0
            geometry = native_search.candidate_geometry(self, placements)
            if geometry is not None and native_search.fast_engine() and hasattr(self,'_batch_native_states'):
                batched=self._batch_native_states(placements,geometry,future_props,garbage)
                if batched is not None:return batched
            for i,(pos, rotation, last, sequence) in enumerate(placements):
                if geometry is None:
                    board, _ = self._simulate_placement(TETROMINOS[piece_id][rotation], pos)
                    state = self._get_board_props(board, (*pos, rotation, piece_id, garbage),
                                                  last_move=last, future_props=future_props)
                else:
                    board=geometry[0][i]
                    self._native_candidate=(board,geometry[1][i],geometry[2][i])
                    try:
                        state=self._get_board_props(board,(*pos,rotation,piece_id,garbage),
                                                    last_move=last,future_props=future_props)
                    finally:
                        del self._native_candidate
                states[(pos, rotation, last)] = (state, sequence)
            return states
        states = {}
        piece_id = self.current_piece
        start_pos = tuple(self.current_pos)
        start_rot = self.current_rotation
        valid = self._valid_origins(piece_id)
        pieces = TETROMINOS[piece_id]
        garbage = self.garbage_queue[0] if self.garbage_queue else 0
        kicks = self.KICKS.get(piece_id, self.KICKS['default'])

        if not allow_soft_drop and start_pos not in valid[start_rot]:
            return states
        initial_last = 'rotate' if not allow_soft_drop and self.last_move == 'rotate' else 'other'
        initial_pos = start_pos
        while (initial_pos[0], initial_pos[1] + 1) in valid[start_rot]:
            initial_pos = (initial_pos[0], initial_pos[1] + 1)
        board, _ = self._simulate_placement(pieces[start_rot], initial_pos)
        initial_state = self._get_board_props(
            board, (*initial_pos, start_rot, piece_id, garbage),
            last_move=initial_last, future_props=future_props)
        states[(initial_pos, start_rot, initial_last)] = (initial_state, [' '])

        # The original search visits the first queued valid-depth path. Dedup
        # at enqueue preserves that order while avoiding duplicate path copies.
        start_last = '' if allow_soft_drop else initial_last
        queue = deque([(start_pos, start_rot, [], 0, start_last)])
        visited = {(start_pos, start_rot, start_last)}

        def enqueue(pos, rot, seq, depth, last, key):
            state_key = (pos, rot, last)
            if depth <= self.MAX_DEPTH and state_key not in visited:
                visited.add(state_key)
                queue.append((pos, rot, seq + [key], depth, last))

        while queue:
            pos, rot, seq, depth, last = queue.popleft()
            down_pos = (pos[0], pos[1] + 1)
            can_go_down = down_pos in valid[rot]
            if (not can_go_down or not allow_soft_drop) and pos in valid[rot]:
                landing = pos
                if not allow_soft_drop:
                    while (landing[0], landing[1] + 1) in valid[rot]:
                        landing = (landing[0], landing[1] + 1)
                landing_last = last if allow_soft_drop else (last or 'other')
                placement_key = (landing, rot, landing_last)
                final_seq = self._add_hard_drop(seq)
                if placement_key not in states or len(final_seq) < len(states[placement_key][1]):
                    board, _ = self._simulate_placement(pieces[rot], landing)
                    state = self._get_board_props(
                        board, (*landing, rot, piece_id, garbage),
                        last_move=landing_last, future_props=future_props)
                    states[placement_key] = (state, final_seq)

            # Keep neighbor order and the historical lateral/rotation depth cap.
            left = (pos[0] - 1, pos[1])
            if left in valid[rot]:
                enqueue(left, rot, seq, depth + 1, 'other', 'a')
            right = (pos[0] + 1, pos[1])
            if right in valid[rot]:
                enqueue(right, rot, seq, depth + 1, 'other', 'd')
            if allow_soft_drop and can_go_down:
                enqueue(down_pos, rot, seq, depth, last or 'other', 's')
            if piece_id != 6:
                for new_rot, key in (((rot + 90) % 360, 'e'), ((rot - 90) % 360, 'q')):
                    for dx, dy in kicks.get((rot, new_rot), [(0, 0)]):
                        kicked = (pos[0] + dx, pos[1] - dy)
                        if kicked in valid[new_rot]:
                            enqueue(kicked, new_rot, seq, depth + 1, 'rotate', key)
                            break
        return states


    def _simulate_placement(self, piece, pos):
        """Return an immutable placed board and hidden-row occupancy flag."""
        board = self._add_piece_to_board(piece, pos)
        is_dead = any(1 in board[i] for i in range(self.hidden_rows))
        return tuple(tuple(row) for row in board), is_dead

    def _get_last_move_type(self, move_seq):
        """Determine if last move was rotation (for T-spin detection)"""
        if not move_seq:
            return ""
        for key in reversed(move_seq):
            if key not in ("s", " "):
                return "rotate" if key in ('q', 'e') else "other"
        return "other"

    def _add_hard_drop(self, move_seq):
        """Add hard drop command, removing trailing soft drops"""
        seq = move_seq[:]
        while seq and seq[-1] == 's':
            seq.pop()
        seq.append(' ')  # Space = hard drop
        return seq


    def play_moves(self, action, render=False, mode="fast", move_seq=None):
        seq = list(move_seq or [" "])
        if action is not None and len(action) >= 3 and action[2]:
            self.hold_piece()
            if self.game_over:
                return 0, 0, True
        if mode == "fast" and action is not None:
            self.current_pos = list(action[0])
            self.current_rotation = action[1]
            self.last_move = self._get_last_move_type(seq)
            return self.hard_drop(self.current_pos, self.current_rotation, render=render)
        if not render:
            landing=native_search.replay_landing(self,seq)
            if landing is not None:
                pos,rot,last=landing
                if last:self.last_move="move" if last==1 else "rotate"
                return self.hard_drop(pos,rot,render=False)
        for key in seq:
            if key == " ":
                return self.hard_drop(self.current_pos, self.current_rotation, render=render)
            movement = {"a": ([-1, 0], 0), "d": ([1, 0], 0),
                        "s": ([0, 1], 0), "q": ([0, 0], -90), "e": ([0, 0], 90)}
            if not self.move(*movement[key]):
                raise RuntimeError("Search produced an invalid movement sequence")
            if render:
                self.render(wait_key=True)
        return self.hard_drop(self.current_pos, self.current_rotation, render=render)

class AdvEnv(intEnv):

    def get_next_states(self, include_hold=True, *, allow_soft_drop=True, search_only=False):
        if self.game_over:
            return {}
        options = {} if allow_soft_drop else {'allow_soft_drop': False}
        if search_only:options['search_only']=True
        states = {(pos, rot, False, last): value for (pos, rot, last), value in super().get_next_states(**options).items()}
        if include_hold and not self.hold_used:
            held = (self.clone_for_search() if native_search.fast_engine() and hasattr(self,'clone_for_search')
                    else copy.deepcopy(self))
            rng = random.getstate()
            try:
                held.hold_piece()
            finally:
                random.setstate(rng)
            if not held.game_over:
                states.update({(pos, rot, True, last): value for (pos, rot, last), value
                               in intEnv.get_next_states(held, future_props=self._get_future_props(True), **options).items()})
        return states


    def _get_future_props(self, hold_used = False):
        future_garbage = self.garbage_queue[0] if self.garbage_queue else 0
        future_garbage_total =sum(self.garbage_queue[1:])
        held_piece = self._get_hold_piece()
        queue = self._get_queue()
        current_piece = self._get_current_piece()
        if not hold_used:
            future_piece = queue[0]
            future_hold = held_piece
            future_queue = queue[1:] + [-1]
        elif held_piece != -1:
            future_piece = queue[0]
            future_hold = current_piece
            future_queue = queue[1:] + [-1]
        else:
            future_piece = queue[1]
            future_hold = current_piece
            future_queue = queue[2:] + [-1, -1]
        return (future_piece, future_hold, future_queue, future_garbage, future_garbage_total)

    def _get_current_piece(self):
        return self.current_piece

    def _get_hold_piece(self):
        hold = self.held_piece if self.held_piece is not None else -1
        return hold

    def _get_queue(self):
        return self.queue

    def _get_garbage(self):
        garbage = self.garbage_queue[0] if self.garbage_queue else 0
        garbage_total = sum(self.garbage_queue)
        return garbage, garbage_total

    def _get_board_props(self, board, action, last_move = "Default", future_props = None):
        """Encode the visible candidate board, scalar context and action for the CNN."""
        native=getattr(self,'_native_candidate',None)
        use_native=native is not None and native[0] is board
        lines, damage, board = self._clear_lines(board, last_move=last_move, action=action if action[0] != -1 else None)
        visible_board = board[self.hidden_rows:]
        board_2d = np.asarray(visible_board, dtype=np.uint8)
        if use_native:
            _,holes,total_bumpiness,sum_height=map(int,native[2])
            # Keep candidate buffers independent, as in the reference path.
            board_2d=board_2d.copy()
        else:
            filled = board_2d == self.MAP_BLOCK
            heights = np.where(filled.any(axis=0), len(visible_board)-filled.argmax(axis=0), 0)
            holes = int((np.maximum.accumulate(filled, axis=0) & ~filled).sum())
            total_bumpiness = int(np.abs(np.diff(heights)).sum())
            sum_height = int(heights.sum())
        if not future_props:
            piece = self._get_current_piece()
            hold = self._get_hold_piece()
            queue = self._get_queue()
            garbage_impending, garbage_total = self._get_garbage()
        else:
            piece, hold, queue, garbage_impending, garbage_total = future_props

        # Return as tuple: (board_2d, scalar_features)
        # Build scalar features: piece, hold, queue (5 items), damage, lines, holes, bumpiness, height, garbage_impending = 14 total
        scalar_features = [piece, hold] + queue + [damage, lines, holes, total_bumpiness, sum_height, garbage_impending, garbage_total]
        return (board_2d, np.asarray(scalar_features, dtype=np.float32), np.asarray(action, dtype=np.float32))

    def get_state_size(self):
        """Size of the state"""
        return (10, 20), 14
