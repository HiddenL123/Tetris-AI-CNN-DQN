"""Conservative pixel observations for a calibrated solo client.

No client internals, hidden board cells or opponent state are read. A fresh empty
board is required; every subsequent locked board must match the predicted board.
"""
from dataclasses import dataclass
import copy
import cv2
import numpy as np
from tetris_ai.tetris import TETROMINOS
from tetris_ai.multiplayer import VersusBoard
from . import jstris_palette
from .observation_timing import profiled, timed_call

PIECE_NAMES=('I','T','L','J','Z','S','O')
# OpenCV hue units (0..179), standard guideline colors.
HUES=np.array([90,145,15,115,0,60,30],dtype=float)


class DetectionError(ValueError):
    pass


class RoundEnded(DetectionError):
    """A likely terminal overlay; input must remain disarmed."""


@profiled('round_overlay')
def check_round_end(image,config):
    if config.get('client')=='jstris' and jstris_palette.possible_round_end(crop(image,config['board'])):
        raise RoundEnded('Possible Jstris round-end overlay; session ended without verifying another lock')


def crop(image,rect):
    x,y,w,h=map(int,rect)
    if min(x,y)<0 or min(w,h)<2 or x+w>image.shape[1] or y+h>image.shape[0]:
        raise DetectionError('Calibration rectangle is outside this screenshot')
    return image[y:y+h,x:x+w]


def color_ids(rgb):
    hsv=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2HSV)
    hue=hsv[...,0].astype(float)
    distance=np.abs(hue[...,None]-HUES)
    distance=np.minimum(distance,180-distance)
    labels=distance.argmin(-1).astype(np.int8)
    labels[(hsv[...,1]<80)|(hsv[...,2]<65)|(distance.min(-1)>19)]=-2
    labels[hsv[...,2]<55]=-1
    return labels


@profiled('slot_classification')
def piece_in_box(image,rect,empty_allowed=False,client=None):
    if client == 'jstris':
        piece=jstris_palette.classify_slot(crop(image,rect),empty_allowed)
        if piece is None:raise DetectionError('Jstris hold/preview not readable with measured palette')
        return piece
    pixels=color_ids(crop(image,rect)).ravel()
    valid=pixels[pixels>=0]
    if len(valid)<max(8,len(pixels)*.015):
        if empty_allowed and np.mean(pixels==-1)>.9:return -1
        raise DetectionError('Preview/hold not readable: use solid standard colors and exclude labels')
    counts=np.bincount(valid,minlength=7);piece=int(counts.argmax())
    if counts[piece]/len(valid)<.9:raise DetectionError('Preview box contains multiple piece colors')
    return piece


@profiled('board_classification')
def board_cells(image,rect,client=None,*,allow_garbage=False):
    patch=crop(image,rect);height,width=patch.shape[:2]
    if client == 'jstris':
        cells=jstris_palette.classify_board(patch)
        unclear=np.argwhere(cells == jstris_palette.UNKNOWN)
        if len(unclear):
            row,col=unclear[0]
            raise DetectionError(f'Uncertain cell row {row+1}, column {col+1}; overlay or unsupported appearance')
        if not allow_garbage and np.any(cells == jstris_palette.GARBAGE):
            raise DetectionError('Gray garbage detected; live input supports fresh solo practice only')
        # Ghost cells are visual guides, not occupied cells. The normal solo
        # legal-state, queue, focus and lock-history checks still apply.
        return np.where((cells >= 7) & (cells < 14), -1, cells).astype(np.int8)
    # Classify all cell interiors in one pass, preserving the 80% vote even
    # when fractional cell sizes give adjacent cells different sample counts.
    def samples(size,n):
        starts=((np.arange(n)+.3)*size/n).astype(int)
        ends=((np.arange(n)+.7)*size/n).astype(int)
        if np.any(ends<=starts):raise DetectionError('Board calibration too small')
        groups=np.repeat(np.arange(n),ends-starts)
        indices=np.arange(len(groups))+(starts-np.cumsum(ends-starts)+(ends-starts))[groups]
        return indices,groups
    ys,rows=samples(height,20)
    xs,cols=samples(width,10)
    labels=color_ids(patch[np.ix_(ys,xs)])
    ids=10*rows[:,None]+cols
    votes=np.bincount((9*ids+labels+2).ravel(),minlength=1800).reshape(200,9)
    cells=votes.argmax(1)-2
    unclear=np.flatnonzero((cells==-2)|(votes.max(1)<.8*votes.sum(1)))
    if len(unclear):
        row,col=divmod(unclear[0],10)
        raise DetectionError(f'Uncertain cell row {row+1}, column {col+1}; animation, ghost or unsupported skin')
    return cells.reshape(20,10).astype(np.int8)


@dataclass
class Observation:
    board: np.ndarray
    piece: int
    origin: tuple
    hold: int
    queue: tuple
    rotation: int=0
    garbage_rows_received: int=0
    garbage_holes: tuple=()

    def signature(self):
        return (self.board.tobytes(),self.piece,self.origin,self.hold,self.queue,self.rotation)


@profiled('active_pose')
def locate_piece(cells,locked,piece,rotation=0):
    active=(cells>=0)&~locked
    if np.any(cells[active]!=piece):raise DetectionError('Unexpected active-piece colors')
    shape=TETROMINOS[piece][rotation];visible=np.argwhere(active)
    if len(visible):
        row,col=visible[0]
        origins={(int(col)-dx,int(row)+2-dy) for dx,dy in shape}
    else:
        # Fully hidden spawn has no visual horizontal information. Only use the
        # standard spawn column, never guess an arbitrary invisible position.
        origins={(3,0),(3,1)}
    matches=[]
    for x,y in origins:
        coordinates=[(x+dx,y+dy) for dx,dy in shape]
        if any(not 0<=xx<10 or not 0<=yy<22 for xx,yy in coordinates):continue
        mask=np.zeros((20,10),bool)
        for xx,yy in coordinates:
            if yy>=2:mask[yy-2,xx]=True
        if np.array_equal(mask,active) and not np.any(mask&locked):matches.append((x,y))
    if len(matches)!=1:raise DetectionError('Falling piece position is ambiguous or unreadable')
    return matches[0]


def practice_garbage_enabled(config):
    return config.get('client')=='jstris' and config.get('practice_garbage') is True


@profiled('observation_validation')
def observe(image,config,locked,expected_piece=None,expected_rotation=0):
    cells=board_cells(image,config['board'],client=config.get('client'),allow_garbage=practice_garbage_enabled(config));occupied=cells>=0
    locked=np.asarray(locked,dtype=bool)
    if locked.shape!=(20,10):raise DetectionError('Expected a 20x10 locked board')
    if np.any(locked & ~occupied):raise DetectionError('Locked board mismatch; restart from an empty game')
    active=occupied & ~locked
    if np.any(cells[active]==jstris_palette.GARBAGE):
        raise DetectionError('Unreconciled garbage in the current piece observation')
    colors=np.unique(cells[active])
    if expected_piece is None:
        if not np.any(locked) and (np.count_nonzero(active)>4 or len(colors)>1):
            raise DetectionError('Initial board is not consistent with a fresh empty game; visible occupied cells exceed one tetromino or have mixed colors. Restart a fresh solo game after the model is ready.')
        if not len(colors):
            raise DetectionError('No visible active piece yet; wait for the first piece to enter the board')
        if len(colors)!=1:raise DetectionError('Initial active piece has mixed colors; observation is uncertain')
        piece=int(colors[0])
    else:
        piece=int(expected_piece)
        if len(colors)>1 or (len(colors)==1 and colors[0]!=piece):raise DetectionError('Unexpected active piece or board mismatch')
    origin=locate_piece(cells,locked,piece,expected_rotation)
    hold=piece_in_box(image,config['hold'],empty_allowed=True,client=config.get('client'))
    if len(config['queue'])!=5:raise DetectionError('Exactly five previews must be calibrated')
    queue=tuple(piece_in_box(image,box,client=config.get('client')) for box in config['queue'])
    return Observation(locked.astype(np.uint8),piece,origin,hold,queue,expected_rotation)


def environment(observation,model,combo=-1,b2b=0,clock=0.):
    env=VersusBoard(seed=0,recovery_weight=model.recovery_weight,observation_version=model.observation_version)
    env.board=[[0]*10 for _ in range(2)]+observation.board.tolist()
    env.current_piece=observation.piece;env.current_pos=list(observation.origin);env.current_rotation=observation.rotation
    env.queue=list(observation.queue);env.held_piece=observation.hold;env.hold_used=False
    env.combo=combo;env.back_to_back=b2b;env.clock=clock
    env.pending=[];env.garbage_queue=[]
    # Explicit missing-opponent defaults. This is a legacy-input adapter, not
    # opponent-blind retraining. Rules remain the balanced simulator proxy.
    env.opponent_height=env.opponent_pending=0.;env.opponent_rate=1.
    return env


@profiled('plan')
def choose(env,model,device='cpu',allow_hold=True,audit=None,audit_stage='initial',allow_soft_drop=False,planner=None,tracker=None,cache=None,guard=None,search_report=None,seed=0,preferred_action=None):
    candidates=timed_call('candidate_search',env.get_next_states,include_hold=allow_hold,allow_soft_drop=allow_soft_drop)
    # Unrestricted search was designed for fresh spawns. During a measured
    # mid-piece replan, the previous successful rotation is still the last
    # non-down movement. Correct the no-new-movement candidate's features.
    if allow_soft_drop and env.last_move=='rotate':
        for action,(state,seq) in list(candidates.items()):
            pos,rot,held,last=action
            if held or any(key not in ('s',' ') for key in seq) or last=='rotate':
                continue
            board,_=env._simulate_placement(TETROMINOS[env.current_piece][rot],pos)
            garbage=env.garbage_queue[0] if env.garbage_queue else 0
            corrected=env._get_board_props(board,(*pos,rot,env.current_piece,garbage),last_move='rotate')
            del candidates[action]
            key=(pos,rot,False,'rotate')
            if key not in candidates or len(seq)<len(candidates[key][1]):
                candidates[key]=(corrected,seq)
    entries=list(candidates.items())
    if not allow_soft_drop and any('s' in value[1] for _,value in entries):
        raise DetectionError('Restricted search produced an unsupported movement')
    if not entries:raise DetectionError('No supported placement')
    if planner is None:
        values=timed_call('model_inference',model.batch_predict,[v[0] for _,v in entries],device)
        selected=int(np.argmax(values))
        if preferred_action is not None:
            selected=next((i for i,(action,_) in enumerate(entries) if action==preferred_action),selected)
    else:
        from tetris_ai.mcts_search import choose as search_choose
        from tetris_ai.bag_search import blind_states
        selected,info=timed_call('mcts_search',search_choose,env,entries,model,tracker,device,
            cache=cache,guard=guard,allow_soft_drop=allow_soft_drop,seed=seed,**planner)
        if search_report is not None:search_report(info)
        # Audit only needs the raw candidate Qs when explicitly enabled.
        values=model.batch_predict(blind_states([v[0] for _,v in entries]),device) if audit is not None else None
    if guard is not None:guard()
    action,(_,sequence)=entries[selected]
    from tetris_ai import native_search
    predicted=env.clone_for_search() if native_search.fast_engine() else copy.deepcopy(env)
    timed_call('prediction_replay',predicted.play_moves,action,mode='realistic',move_seq=sequence)
    if audit is not None:
        from .decision_audit import decision_payload,safe_emit
        safe_emit(audit,'model_decision',lambda:decision_payload(env,model,entries,values,selected,predicted,len(candidates),audit_stage,search_mode='soft_drop_enabled' if allow_soft_drop else 'hard_drop_only'))
    if any(any(row) for row in predicted.board[:2]) or predicted.game_over:
        raise DetectionError('Predicted top-out/hidden occupancy; stop rather than assume unseen cells')
    return action,list(sequence),predicted


@profiled('queue_read')
def read_queue(image,config):
    return tuple(piece_in_box(image,box,client=config.get('client')) for box in config['queue'])


@profiled('landing_replay')
def same_landing(env,remaining,predicted):
    """Replay from a measured lower row, including kicks and line clears."""
    if not remaining or remaining[-1]!=' ':return False
    trial=copy.deepcopy(env)
    try:
        trial.play_moves(None,mode='realistic',move_seq=remaining)
    except RuntimeError:
        return False
    return (not trial.game_over and trial.board==predicted.board
            and trial.combo==predicted.combo and trial.back_to_back==predicted.back_to_back
            and trial.last_spin==predicted.last_spin and trial.last_attack==predicted.last_attack)


@profiled('lock_reconciliation')
def reconcile_advance(image,config,previous,predicted=None):
    """Accept the actual legal lock after a queue advance, not only our chosen lock.

    Reconstruct combo/B2B only when all matching legal placements agree. This
    avoids inventing tactical state after a missed rotation or uncertain spin.
    """
    queue=read_queue(image,config)
    if queue[:4]!=tuple(previous.queue[1:]):
        raise DetectionError('Queue changed by more than one known piece or game reset; cannot infer current piece safely')
    current=previous.queue[0]
    if practice_garbage_enabled(config):
        return reconcile_practice_advance(image,config,previous,predicted,queue,current)
    if predicted is not None:
        try:
            observation=observe(image,config,np.asarray(predicted.board[2:]),current)
            if observation.hold==previous.held_piece:return observation,predicted.combo,predicted.back_to_back,False
        except DetectionError:pass
    # Try alternative legal placements against the screen. Pixel classification
    # happens once; the candidate's own board provides an unambiguous active-piece mask.
    cells=board_cells(image,config['board'],client=config.get('client'));occupied=cells>=0;hold=piece_in_box(image,config['hold'],empty_allowed=True,client=config.get('client'))
    if hold!=previous.held_piece:raise DetectionError('Unexpected hold change during placement')
    outcomes=[];observation=None
    for action,(state,sequence) in previous.get_next_states(include_hold=False).items():
        locked=np.asarray(state[0],dtype=bool)
        if np.any(locked & ~occupied):continue
        active=occupied & ~locked
        if np.any(cells[active]!=current):continue
        try:origin=locate_piece(cells,locked,current)
        except DetectionError:continue
        actual=copy.deepcopy(previous);actual.play_moves(action,mode='realistic',move_seq=sequence)
        if actual.game_over or any(any(row) for row in actual.board[:2]):continue
        outcomes.append((actual.combo,actual.back_to_back,locked.tobytes(),origin))
        observation=Observation(locked.astype(np.uint8),current,origin,hold,queue)
    if not outcomes:raise DetectionError('New queue observed, but board is not a recognizable legal placement')
    if len(set(outcomes))!=1:raise DetectionError('New board has ambiguous combo/spin history; input remains paused')
    return observation,outcomes[0][0],outcomes[0][1],True


@profiled('garbage_reconciliation')
def reconcile_practice_advance(image,config,previous,predicted,queue,current):
    """Practice-only lock verification with visible gray rows; no packet guesses.

    A shift must preserve the predicted occupancy, not lose hidden cells,
    have exactly one hole per newly visible gray row, and leave exactly the
    observed next active piece. The outer loop requires two matching frames.
    """
    from .garbage_observation import visible_insertions
    cells=board_cells(image,config['board'],client='jstris',allow_garbage=True)
    hold=piece_in_box(image,config['hold'],empty_allowed=True,client='jstris')
    if hold!=previous.held_piece:
        raise DetectionError('Unexpected hold change during placement')

    def matching(board):
        for locked,shift in visible_insertions(board,cells,garbage_id=jstris_palette.GARBAGE):
            try:origin=locate_piece(cells,locked,current)
            except DetectionError:continue
            yield Observation(locked.astype(np.uint8),current,origin,hold,queue,
                              garbage_rows_received=shift.rows,garbage_holes=shift.holes)

    if predicted is not None and not predicted.game_over and not any(any(row) for row in predicted.board[:2]):
        matches=list(matching(predicted.board[2:]))
        if len(matches)==1:
            return matches[0],predicted.combo,predicted.back_to_back,False
        if len(matches)>1:
            raise DetectionError('Ambiguous garbage shift; input remains paused')

    # Preserve the existing alternate-landing verification, but only accept
    # a single observed board, active pose, garbage shift and tactical state.
    outcomes={}
    for action,(state,sequence) in previous.get_next_states(include_hold=False).items():
        matches=list(matching(state[0]))
        if not matches:continue
        actual=copy.deepcopy(previous)
        actual.play_moves(action,mode='realistic',move_seq=sequence)
        if actual.game_over or any(any(row) for row in actual.board[:2]):
            continue
        if not np.array_equal(actual.board[2:],state[0]):
            continue
        for seen in matches:
            key=(seen.board.tobytes(),seen.origin,seen.garbage_rows_received,
                 seen.garbage_holes,actual.combo,actual.back_to_back)
            outcomes[key]=(seen,actual.combo,actual.back_to_back,True)
    if len(outcomes)!=1:
        raise DetectionError('Observed lock/garbage shift is unexplained or ambiguous; input remains paused')
    return next(iter(outcomes.values()))
