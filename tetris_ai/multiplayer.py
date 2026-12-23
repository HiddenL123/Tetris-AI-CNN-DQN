"""Two-board versus simulator with explicit, placement-clock garbage timing."""
from dataclasses import dataclass
import copy
from . import native_search
from .packed_board import PackedBoard
import random
import numpy as np
from .env import AdvEnv
from .rules import Rules, RULE_FEATURES, choose_rules
from .learning import board_health, potential_from_health, recoverability_potential, potential_reward

CONTEXT_FEATURES = 12
SCALAR_FEATURES = 14 + CONTEXT_FEATURES + RULE_FEATURES
V5_FEATURE_NAMES = ("post_combo", "post_b2b", "mini_clear", "full_spin_clear",
                    "cancelled", "sent", "due_at_lock", "received_at_lock",
                    "pending_after_lock", "due_in_2", "due_in_3", "due_in_4")


def scalar_features(version):
    if version not in (3, 4, 5):
        raise ValueError("Supported observation versions are 3, 4 and 5")
    return SCALAR_FEATURES-1 if version == 3 else SCALAR_FEATURES + (len(V5_FEATURE_NAMES) if version == 5 else 0)

@dataclass
class Packet:
    lines: int
    due: float

class VersusBoard(AdvEnv):
    def __init__(self, rules=None, seed=None, recovery_weight=0., observation_version=4):
        scalar_features(observation_version)
        self.recovery_weight = recovery_weight
        self.observation_version = observation_version
        self.piece_rng = random.Random(seed if seed is not None else random.getrandbits(64))
        self.rules = rules or Rules()
        super().__init__()

    def reset(self):
        self.combo = -1
        self.pending = []
        self.clock = 0.
        self.last_lines = self.last_attack = 0
        self.last_spin = 'No'
        self.sent = self.cancelled = self.received = self.generated = 0
        self.last_sent = self.last_cancelled = self.last_received = 0
        self.opponent_height = 0.
        self.opponent_pending = 0.
        self.opponent_rate = 1.
        self.placement_rate = 1.
        return super().reset()

    def clone_for_search(self):
        """Lightweight branch copy of the mutable gameplay fields."""
        if type(self) is not VersusBoard:
            return copy.deepcopy(self)
        child=copy.copy(self)
        child.board=self.board if isinstance(self.board,PackedBoard) else [row[:] for row in self.board]
        child.queue=list(self.queue);child.bag=list(self.bag)
        child.current_pos=list(self.current_pos);child.garbage_queue=list(self.garbage_queue)
        child.pending=[Packet(p.lines,p.due) for p in self.pending]
        if hasattr(self,'garbage_origin'):child.garbage_origin=list(self.garbage_origin)
        # One transition consumes at most two pieces. Clone the RNG if a
        # refill could occur; sampled search bags always contain enough pieces.
        if len(self.bag)<2:child.piece_rng=copy.copy(self.piece_rng)
        return child

    def is_valid_position(self,piece,pos):
        if isinstance(self.board,PackedBoard):return self.board.valid(piece,pos)
        return super().is_valid_position(piece,pos)

    def _clear_lines(self, board, last_move="Default", action=None):
        pos, rot, piece = (self.current_pos,self.current_rotation,self.current_piece) if action is None else (action[:2],action[2],action[3])
        spin = self.check_t_spin(board,pos,rot,piece,last_move)
        lines, _, cleared = super()._clear_lines(board,last_move,action)
        damage = self.rules.attack(lines,spin,self.combo+1,self.back_to_back,
                                   perfect=lines>0 and not any(any(row) for row in cleared))
        return lines, damage, cleared

    def _new_round(self, piece_fall=False, scoring=True):
        if piece_fall and type(self) is VersusBoard and not hasattr(self,'garbage_origin'):
            locked=native_search.lock_geometry(self)
            if locked is not None:
                cleared,lines,spin,perfect=locked
                b2b=self.back_to_back
                attack=self.rules.attack(lines,spin,self.combo+1,b2b,perfect=lines>0 and perfect)
                self.board=cleared
                self.hold_used=False
                self.lines_cleared+=lines
                score=1+lines**2*self.BOARD_WIDTH
                if scoring:
                    self.score+=score;self.round_score+=score
                    self.damage_score+=attack;self.round_damage_score+=attack
                self.last_lines,self.last_attack,self.last_spin=lines,attack,spin
                self.combo=self.combo+1 if lines else -1
                self.back_to_back=(b2b+1 if lines==4 or spin!="No" else 0) if lines else b2b
                self.generated+=attack
                super()._new_round(False,scoring)
                return score,attack
        if piece_fall and isinstance(self.board,PackedBoard):
            raise RuntimeError('Packed search lock must use valid native geometry')
        if piece_fall:
            placed = self._add_piece_to_board(self._get_rotated_piece(self.current_rotation),self.current_pos)
            spin = self.check_t_spin(placed,self.current_pos,self.current_rotation,self.current_piece,self.last_move)
            lines,attack,_ = self._clear_lines(placed)
            if hasattr(self,'garbage_origin'):
                kept = [tag for row,tag in zip(placed,self.garbage_origin) if not all(row)]
                self.last_excavated = sum(self.garbage_origin)-sum(kept)
                self.garbage_origin = [False]*lines+kept
            b2b = self.back_to_back
        result = super()._new_round(piece_fall,scoring)
        if piece_fall:
            self.last_lines,self.last_attack = lines,attack
            self.last_spin = spin
            self.combo = self.combo+1 if lines else -1
            self.back_to_back = (b2b+1 if lines==4 or spin!="No" else 0) if lines else b2b
            self.generated += attack
        return result

    def visible_height(self):
        """Only the first occupied visible row is needed for opponent context."""
        if isinstance(self.board, PackedBoard):
            for y, mask in enumerate(self.board.rows[self.hidden_rows:], self.hidden_rows):
                if mask:
                    return len(self.board) - y
        else:
            for y in range(self.hidden_rows, len(self.board)):
                if self.MAP_BLOCK in self.board[y]:
                    return len(self.board) - y
        return 0

    def _observation_context(self):
        total = sum(p.lines for p in self.pending)
        due = sum(p.lines for p in self.pending if p.due <= self.clock)
        wait = min((max(0.,p.due-self.clock) for p in self.pending),default=0.)
        context = [self.combo/10,self.back_to_back/10,total/22,due/22,wait/5,
                   len(self.pending)/10,self.opponent_height/20,self.opponent_pending/22,
                   self.opponent_rate/2,self.clock/300,self.placement_rate/2]
        extra = context+self.rules.vector()
        if self.observation_version >= 4:
            potential=(native_search.packed_potential(self.board,self.hidden_rows)
                       if isinstance(self.board,PackedBoard)
                       else recoverability_potential(self.board[self.hidden_rows:]))
            extra.append(self.recovery_weight*potential)
        return np.asarray(extra, dtype=np.float32)

    def get_next_states(self, include_hold=True, *, allow_soft_drop=True, search_only=False):
        if native_search.full_enabled() and not search_only:
            from .native_full_search import supports, probe
            if supports(self):
                return probe(self,allow_soft_drop,root_paths=True,include_hold=include_hold)
        # All placements (including hold) share the pre-action battle context.
        # Scope the cache to this search so direct board/context changes stay safe.
        self._candidate_context = self._observation_context()
        try:
            options = {} if allow_soft_drop else {'allow_soft_drop': False}
            if search_only:options['search_only']=True
            return super().get_next_states(include_hold=include_hold, **options)
        finally:
            del self._candidate_context

    def _batch_native_states(self,placements,geometry,future_props,garbage):
        """Assemble candidate observations in contiguous arrays.

        Geometry is native; Python still owns exact attack rules and the
        projected v5 context. Identical context calculations are shared.
        """
        if type(self) is not VersusBoard:return None
        placed,cleared,stats=geometry
        n=len(placements)
        if not n:return {}
        piece,hold,queue,impending,total=future_props
        extra = getattr(self, '_candidate_context', None)
        if extra is None:
            extra = self._observation_context()
        projected = self.observation_version == 5
        width = 14 + len(extra) + (len(V5_FEATURE_NAMES) if projected else 0)
        combined = np.empty((n, width), dtype=np.float32)
        combined[:, :7] = [piece, hold, *queue]
        combined[:, 8:12] = stats
        combined[:, 12:14] = [impending, total]
        actions = np.asarray([(x, y, rot, self.current_piece, garbage)
                              for (x, y), rot, _, _ in placements], dtype=np.float32)
        if projected:
            combined[:, 14:14+len(extra)-1] = extra[:-1]
            combined[:, -1] = extra[-1]
            projection = combined[:, 14+len(extra)-1:-1]
        else:
            combined[:, 14:] = extra

        # Non-clears share attack and pending-packet projections regardless of pose.
        clears = np.flatnonzero(stats[:, 0])
        if len(clears) < n:
            combined[:, 7] = self.rules.attack(0, 'No', self.combo+1, self.back_to_back, perfect=False)
            if projected:
                i = int(np.argmin(stats[:, 0]))
                pos, rot, last, _ = placements[i]
                action = (*pos, rot, self.current_piece, garbage)
                projection[:] = self._projected_features(placed[i], action, last, combined[i])
        attacks = {}
        projections = {}
        for i in clears:
            pos, rot, last, _ = placements[i]
            lines = int(stats[i, 0])
            spin = self.check_t_spin(placed[i], pos, rot, self.current_piece, last)
            perfect = not cleared[i].any()
            key = (lines, spin, perfect)
            if key not in attacks:
                attacks[key] = self.rules.attack(lines, spin, self.combo+1, self.back_to_back, perfect=perfect)
            combined[i, 7] = attacks[key]
            if projected:
                if key not in projections:
                    action = (*pos, rot, self.current_piece, garbage)
                    projections[key] = self._projected_features(placed[i], action, last, combined[i])
                projection[i] = projections[key]
        if isinstance(self.board,PackedBoard):
            # Immutable views into contiguous candidate batches. Hypothetical
            # inference and expansion caches never mutate these arrays.
            cleared.flags.writeable=False;combined.flags.writeable=False;actions.flags.writeable=False
            return {(pos,rot,last):((cleared[i,self.hidden_rows:],combined[i],actions[i]),seq)
                    for i,(pos,rot,last,seq) in enumerate(placements)}
        return {(pos,rot,last):((cleared[i,self.hidden_rows:].copy(),combined[i].copy(),actions[i].copy()),seq)
                for i,(pos,rot,last,seq) in enumerate(placements)}

    def _get_board_props(self, board, action, last_move="Default", future_props=None):
        visible, scalars, features = super()._get_board_props(board,action,last_move,future_props)
        extra = getattr(self, "_candidate_context", None)
        if extra is None:
            extra = self._observation_context()
        if self.observation_version == 5:
            # Preserve the v4 prefix and keep current potential last for base-Q correction.
            projected = self._projected_features(board, action, last_move, scalars)
            extra = np.concatenate((extra[:-1], projected, extra[-1:]))
        return visible, np.concatenate((scalars, extra)), features

    def _projected_features(self, board, action, last_move, scalars):
        """Known lock consequences only; no sampled garbage holes or opponent future moves.

        Later horizons describe today's pending queue after cancellation, before
        insertion. They do not simulate future attacks, clears or cancellation.
        """
        lines, attack = int(scalars[8]), int(scalars[7])
        pos, rot, piece = ((self.current_pos, self.current_rotation, self.current_piece)
                           if action[0] == -1 else (action[:2], action[2], action[3]))
        spin = self.check_t_spin(board, pos, rot, piece, last_move) if lines else "No"
        combo = self.combo+1 if lines else -1
        b2b = (self.back_to_back+1 if lines == 4 or spin != "No" else 0) if lines else self.back_to_back
        remaining = []
        outgoing = attack
        for packet in self.pending:
            cancelled = min(outgoing, packet.lines)
            outgoing -= cancelled
            if packet.lines > cancelled:
                remaining.append((packet.lines-cancelled, packet.due))
        # The enemy can lock at the current match clock; the learner advances it.
        lock_time = getattr(self, "next_lock_clock", None)
        if lock_time is None:
            lock_time = self.clock+1/self.placement_rate
        due = [sum(amount for amount, when in remaining
                   if when <= lock_time+offset/self.placement_rate) for offset in range(4)]
        received = 0 if lines and self.rules.block_on_clear else min(self.rules.receive_cap, due[0])
        return np.asarray([combo/10, b2b/10, float(spin == "T Mini"), float(spin == "T Full"),
                           (attack-outgoing)/22, outgoing/22, due[0]/22, received/22,
                           (sum(amount for amount, _ in remaining)-received)/22,
                           due[1]/22, due[2]/22, due[3]/22], dtype=np.float32)

    def get_state_size(self):
        return (10,20), scalar_features(self.observation_version)

    def enqueue(self, lines):
        if lines > 0:
            self.pending.append(Packet(int(lines),self.clock+self.rules.delay))

    def resolve_garbage(self, rng):
        """Cancel oldest pending packets, then insert due garbage after a lock.

        Generated = cancelled + sent. Only actual outgoing lines count as sent.
        Arrival holes are sampled on insertion, never exposed in observations.
        """
        attack = self.last_attack
        self.last_cancelled = self.last_received = 0
        for packet in self.pending:
            cancelled = min(attack,packet.lines)
            packet.lines -= cancelled; attack -= cancelled
            self.last_cancelled += cancelled
        self.pending = [p for p in self.pending if p.lines]
        self.last_sent = attack
        self.sent += attack; self.cancelled += self.last_cancelled
        if not (self.last_lines and self.rules.block_on_clear):
            capacity = self.rules.receive_cap
            for packet in self.pending:
                if packet.due > self.clock or capacity == 0:
                    continue
                count = min(capacity,packet.lines)
                packet.lines -= count; capacity -= count
                hole = rng.randrange(10)
                for row_index in range(count):
                    if row_index and rng.random() < self.rules.messiness:
                        hole = rng.randrange(10)
                    if any(self.board[0]):
                        self.game_over = True
                    self.board.pop(0)
                    self.board.append([int(x!=hole) for x in range(10)])
                    if hasattr(self,'garbage_origin'):
                        self.garbage_origin.pop(0)
                        self.garbage_origin.append(True)
                self.last_received += count
            self.pending = [p for p in self.pending if p.lines]
        self.received += self.last_received
        if not self.is_valid_position(self._get_rotated_piece(self.current_rotation),self.current_pos):
            self.game_over = True
        return attack

OPPONENTS = ("balanced", "aggressive", "defensive")

def heuristic_choice(candidates, style="balanced"):
    entries = list(candidates.items())
    weights = {"balanced":(1.,1.,.15,.08), "aggressive":(2.5,.7,.1,.05),
               "defensive":(.5,1.5,.2,.12)}[style]
    def value(entry):
        s=entry[1][0][1]
        attack,holes,bump,height=weights
        return attack*s[7] - holes*s[9] - bump*s[10] - height*s[11] + .2*s[8]
    return max(entries,key=value)

class BattleMatch:
    """A real opponent board; one learner placement advances a fixed duration.

    Opponent placements use a rate accumulator. This is a coarse timing model,
    not frame-accurate gravity/lock delay. A cap is a draw, never a fake win.
    """
    def __init__(self, profile="mixed", opponent="mixed", seed=42, max_pieces=1000,
                 player_pps=1., vary=False, recovery_weight=0., recovery_probability=0.,
                 discount=.99, observation_version=4):
        if max_pieces <= 0 or player_pps <= 0:
            raise ValueError("Positive match cap and placement speed required")
        if not 0 <= recovery_weight <= 1 or not 0 <= recovery_probability <= 1:
            raise ValueError("Recovery weight/probability must be in [0,1]")
        if not 0 < discount <= 1:
            raise ValueError("Discount must be in (0,1]")
        self.recovery_weight,self.recovery_probability = recovery_weight,recovery_probability
        self.discount,self.observation_version = discount,observation_version
        self.profile,self.opponent,self.max_pieces = profile,opponent,max_pieces
        self.player_pps,self.vary = player_pps,vary
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        rules=choose_rules(self.profile,self.rng,self.vary)
        self.player=VersusBoard(rules,seed=self.rng.getrandbits(64),
                                recovery_weight=self.recovery_weight,observation_version=self.observation_version)
        self.enemy=VersusBoard(rules,seed=self.rng.getrandbits(64),
                                recovery_weight=self.recovery_weight,observation_version=self.observation_version)
        self.style=self.rng.choice(OPPONENTS) if self.opponent=="mixed" else self.opponent
        self.enemy_pps={"balanced":1.,"aggressive":1.3,"defensive":.8}[self.style]*self.player_pps
        self.credit=self.clock=0.
        self.pieces=0
        self.outcome=None
        self.recovery_start = False
        self.initial_garbage = 0
        if self.recovery_probability and self.rng.random() < self.recovery_probability:
            self.recovery_start = True
            self.initial_garbage = self.rng.randint(*getattr(self, 'recovery_lines', (2,4)))
            for board in (self.player,self.enemy):
                # A reachable multiplayer state: insert a real garbage packet while
                # both boards are empty. Do not fabricate a convenient piece queue.
                board.enqueue(self.initial_garbage)
                board.clock=board.rules.delay
                board.resolve_garbage(self.rng)
                board.clock=0.
                board.received=board.last_received=0
        self.peak_holes = self.peak_height = 0
        self.last_reward_parts = {"base":0., "recovery":0., "total":0.}
        self._context()
        return None

    def _context(self):
        for own,other,rate in ((self.player,self.enemy,self.enemy_pps),(self.enemy,self.player,self.player_pps)):
            own.clock=self.clock
            own.opponent_height=other.visible_height()
            own.opponent_pending=sum(p.lines for p in other.pending)
            own.opponent_rate=rate
            own.placement_rate=self.player_pps if own is self.player else self.enemy_pps
            if own.observation_version == 5:
                own.next_lock_clock=self.clock+1/self.player_pps if own is self.player else self.clock

    def set_opponent_model(self, model):
        """Choose the enemy encoder without changing its board, queue or speed."""
        self.enemy.observation_version = self.observation_version if model is None else model.observation_version
        self.enemy.recovery_weight = self.recovery_weight if model is None else model.recovery_weight
        self._context()

    def get_next_states(self):
        self._context()
        return {} if self.outcome else self.player.get_next_states()

    def step(self, action, sequence, mode="fast", render=False, opponent_model=None, *, opponent_chooser=None, opponent_move_provider=None):
        if self.outcome:
            raise RuntimeError("Reset a finished match before stepping")
        if opponent_move_provider is not None and (opponent_model is not None or opponent_chooser is not None):
            raise ValueError('Use one opponent policy interface')
        if opponent_model is not None and self.enemy.observation_version != opponent_model.observation_version:
            raise ValueError('Opponent observation mismatch; call set_opponent_model before play')
        before_phi=self.recovery_weight*recoverability_potential(self.player.board[self.player.hidden_rows:])
        self.player.play_moves(action,mode=mode,move_seq=sequence,render=render)
        self.pieces+=1
        self.clock+=1/self.player_pps
        self._context()
        attack=self.player.resolve_garbage(self.rng)
        self.enemy.enqueue(attack)
        self.credit+=self.enemy_pps/self.player_pps
        while self.credit>=1 and not self.player.game_over and not self.enemy.game_over:
            self.credit-=1
            self._context()
            if opponent_move_provider is not None:
                # Trusted native legal-move provider; avoid computing DQN
                # candidate afterstates just to feed a V2 policy.
                move=opponent_move_provider(self.enemy)
                if move is None:
                    self.enemy.game_over=True
                    break
                enemy_action,seq=move
                if not seq:raise ValueError('Opponent provider requires a legal movement witness')
            else:
                candidates=self.enemy.get_next_states()
                if not candidates:
                    self.enemy.game_over=True
                    break
                if opponent_chooser is not None:
                    enemy_action=opponent_chooser(self.enemy,candidates)
                    if enemy_action not in candidates:raise ValueError('Opponent chooser returned an illegal action')
                    _,seq=candidates[enemy_action]
                elif opponent_model is None:
                    enemy_action,(_,seq)=heuristic_choice(candidates,self.style)
                else:
                    entries=list(candidates.items())
                    device=next(opponent_model.parameters()).device
                    values=opponent_model.batch_predict([v[0] for _,v in entries],device)
                    enemy_action,(_,seq)=entries[int(np.argmax(values))]
            self.enemy.play_moves(enemy_action,move_seq=seq,mode='realistic' if opponent_chooser is not None or opponent_move_provider is not None else 'fast')
            self.player.enqueue(self.enemy.resolve_garbage(self.rng))
            if hasattr(self,'exposure_counts'):
                self.exposure_counts['opponent_placements'] += 1
                self.exposure_counts['cnn_decisions' if opponent_model is not None or opponent_move_provider is not None else 'heuristic_decisions'] += 1
                self.exposure_counts['opponent_generated'] += self.enemy.last_attack
                self.exposure_counts['opponent_sent'] += self.enemy.last_sent
        if self.player.game_over and self.enemy.game_over:
            self.outcome="draw"
        elif self.player.game_over:
            self.outcome="loss"
        elif self.enemy.game_over:
            self.outcome="win"
        elif self.pieces>=self.max_pieces:
            self.outcome="capped"
        # Bounded shaping cannot overwhelm the terminal result within one turn.
        shaping=min(1., .05*self.player.last_sent+.025*self.player.last_cancelled)
        base_reward=shaping+({"win":10.,"loss":-10.}.get(self.outcome,0.))
        health=board_health(self.player.board[self.player.hidden_rows:])
        self.peak_holes=max(self.peak_holes,health["holes"])
        self.peak_height=max(self.peak_height,health["height"])
        after_phi=self.recovery_weight*potential_from_health(health)
        recovery_reward=potential_reward(before_phi,after_phi,self.discount,self.outcome is not None)
        reward=base_reward+recovery_reward
        self.last_reward_parts={"base":base_reward,"recovery":recovery_reward,"total":reward}
        self._context()
        return reward, self.outcome is not None

    def metrics(self):
        p=self.player
        return dict(profile=p.rules.name,opponent=self.style,outcome=self.outcome,
                    recovery_start=self.recovery_start,initial_garbage=self.initial_garbage,
                    peak_holes=self.peak_holes,peak_height=self.peak_height,
                    pieces=self.pieces,lines=p.lines_cleared,sent=p.sent,cancelled=p.cancelled,
                    received=p.received,generated=p.generated,
                    attack_per_piece=p.sent/max(1,self.pieces),
                    attack_per_minute=60*p.sent/max(self.clock,1e-9))
