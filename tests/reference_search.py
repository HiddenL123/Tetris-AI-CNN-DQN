"""Frozen pre-optimization search oracle; do not use in production."""
from collections import deque
from typing import Dict, Tuple
from tetris_ai.tetris import TETROMINOS

def reference_search(self, future_props=None) -> Dict[Tuple[Tuple[int, int], int], Tuple]:
    """
        Get all possible next states using BFS.
        """
    if future_props is None:
        future_props = self._get_future_props()
    states = {}
    visited = set()
    piece_id = self.current_piece
    start_pos = tuple(self.current_pos)
    start_rot = self.current_rotation
    initial_pos = list(self.current_pos)
    piece = TETROMINOS[self.current_piece][self.current_rotation]
    while self.is_valid_position(piece, [initial_pos[0], initial_pos[1] + 1]):
        initial_pos[1] += 1
    board, dead = self._simulate_placement(piece, initial_pos)
    initial_state = self._get_board_props(board, (initial_pos[0], initial_pos[1], start_rot, self.current_piece, self.garbage_queue[0] if self.garbage_queue else 0), last_move=self._get_last_move_type([' ']), future_props=future_props)
    states[tuple(initial_pos), self.current_rotation, 'other'] = (initial_state, [' '])
    queue = deque([(start_pos, start_rot, [], 0)])
    while queue:
        pos, rot, move_seq, depth = queue.popleft()
        if depth > self.MAX_DEPTH:
            continue
        state_key = (pos, rot, self._get_last_move_type(move_seq))
        if state_key in visited:
            continue
        visited.add(state_key)
        piece = TETROMINOS[piece_id][rot]
        down_pos = (pos[0], pos[1] + 1)
        can_go_down = self.is_valid_position(piece, down_pos)
        if not can_go_down:
            if self.is_valid_position(piece, pos):
                board, dead = self._simulate_placement(piece, pos)
                if board:
                    final_seq = self._add_hard_drop(move_seq)
                    placement_key = (pos, rot, self._get_last_move_type(move_seq))
                    if placement_key not in states or len(final_seq) < len(states[placement_key][1]):
                        state = self._get_board_props(board, (pos[0], pos[1], rot, piece_id, self.garbage_queue[0] if self.garbage_queue else 0), last_move=self._get_last_move_type(move_seq), future_props=future_props)
                        states[placement_key] = (state, final_seq)
        left_pos = (pos[0] - 1, pos[1])
        if self.is_valid_position(piece, left_pos):
            queue.append((left_pos, rot, move_seq + ['a'], depth + 1))
        right_pos = (pos[0] + 1, pos[1])
        if self.is_valid_position(piece, right_pos):
            queue.append((right_pos, rot, move_seq + ['d'], depth + 1))
        if can_go_down:
            queue.append((down_pos, rot, move_seq + ['s'], depth))
        if piece_id != 6:
            new_rot_cw = (rot + 90) % 360
            _try_rotation(self, queue, piece_id, pos, rot, new_rot_cw, move_seq + ['e'], depth + 1)
            new_rot_ccw = (rot - 90) % 360
            _try_rotation(self, queue, piece_id, pos, rot, new_rot_ccw, move_seq + ['q'], depth + 1)
    return states


def _try_rotation(self, queue, piece_id, pos, from_rot, to_rot, move_seq, depth):
    """Try rotation with wall kicks"""
    new_piece = TETROMINOS[piece_id][to_rot]
    kick_table = self.KICKS.get(piece_id, self.KICKS['default'])
    kicks = kick_table.get((from_rot, to_rot), [(0, 0)])
    for kick_x, kick_y in kicks:
        kicked_pos = (pos[0] + kick_x, pos[1] - kick_y)
        if self.is_valid_position(new_piece, kicked_pos):
            queue.append((kicked_pos, to_rot, move_seq, depth))
            break
