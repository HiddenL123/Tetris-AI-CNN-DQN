"""Thin ABI-8 adapter: native MCTS owns internal game and search algorithms."""
import ctypes as ct
import time
from types import SimpleNamespace

import numpy as np

from . import native_search as native
from .multiplayer import VersusBoard, scalar_features
from .packed_board import PackedBoard
from .tetris import TSPIN_CHECK

I=ct.c_int32
D=ct.c_double
F=ct.c_float
U=ct.c_uint8
R=ct.c_uint16
P=ct.c_void_p
IP=ct.POINTER(I)
DP=ct.POINTER(D)
FP=ct.POINTER(F)
UP=ct.POINTER(U)
RP=ct.POINTER(R)
LP=ct.POINTER(ct.c_uint64)
EVAL=ct.CFUNCTYPE(ct.c_int,P,UP,FP,FP,ct.c_int,ct.c_int,DP)
GUARD=ct.CFUNCTYPE(ct.c_int,P)


class Config(ct.Structure):
    _fields_=[('shapes',IP),('kicks',IP),('counts',IP),('corners',IP),('attacks',IP),('rule_vec',DP)]
    _fields_ += [(x,ct.c_int) for x in (
        'version scalar_count max_depth soft root_dedup internal_dedup geometry graph qcache persistent coverage '
        'cap block garbage garbage_total depth root_width scenarios simulations batch backup_mean reroot reroot_eligible').split()]
    _fields_ += [(x,D) for x in 'recovery messiness exploration temperature k alpha budget_ms'.split()]


class Stats(ct.Structure):
    _fields_=[(x,D) for x in 'candidate_ms inference_ms simulation_ms cache_ms'.split()]
    _fields_ += [(x,ct.c_int) for x in (
        'evaluated_candidates predictions expanded root_duplicates pathless_candidates '
        'sample_hits sample_misses frontier_duplicates graph_hits graph_nodes expansion_hits expansion_misses '
        'geometry_cache_hits geometry_cache_misses reroot_matches reroot_nodes reroot_inputs reroot_q_hits '
        'reroot_edges reroot_visits retained_nodes retained_bytes unique_boards unique_public_states unique_sampled_states complete root_count baseline selected').split()]


class Result(ct.Structure):
    _fields_=[('value',D),('placements',I),('generated',I),('tsd',I),('survived',I)]


def _ptr(a,kind):
    return a.ctypes.data_as(kind)


def _configure():
    lib=native._load()
    if lib is None:raise RuntimeError('Native search library unavailable; rebuild ABI 9')
    lib.tetris_full_session_create.argtypes=[];lib.tetris_full_session_create.restype=P
    lib.tetris_full_session_destroy.argtypes=[P];lib.tetris_full_session_destroy.restype=None
    lib.tetris_full_search.argtypes=[
        P,ct.POINTER(Config),RP,IP,DP,IP,DP,I,IP,I,LP,IP,UP,IP,I,
        UP,FP,FP,EVAL,GUARD,P,ct.POINTER(Stats),IP,DP,DP,ct.POINTER(Result)]
    lib.tetris_full_search.restype=I
    lib.tetris_full_probe.argtypes=[ct.POINTER(Config),RP,IP,DP,IP,DP,I,IP,I,IP,UP,FP,FP,I,I,I,UP,I,IP]
    lib.tetris_full_probe.restype=I
    lib.tetris_public_bags.argtypes=[I,LP,I,I,IP];lib.tetris_public_bags.restype=I
    return lib


class Session:
    """Own C++ bounded caches; EvaluationCache.bind invalidates on weight change."""
    def __init__(self):
        self.lib=_configure()
        self.handle=self.lib.tetris_full_session_create()
        if not self.handle:raise MemoryError('Cannot allocate native search session')
    def close(self):
        if getattr(self,'handle',None):
            self.lib.tetris_full_session_destroy(self.handle);self.handle=None
    def __del__(self):
        self.close()


def supports(board):
    return (type(board) is VersusBoard and not hasattr(board,'garbage_origin')
            and 'KICKS' not in board.__dict__ and board.BOARD_HEIGHT==22
            and board.hidden_rows==2 and len(board.queue)==5 and board.observation_version in (3,4,5)
            and native.mcts_precision()=='fp32' and native.exact_kernels()
            and native.movegen()=='bitparallel' and native.v13_enabled('qcache')
            and native.v13_enabled('persistent') and native.v12_enabled('paths'))


def _tables(board):
    shapes=np.ascontiguousarray([native._shapes(p) for p in range(7)],dtype=np.int32)
    pairs=[native._kick_arrays(native._kick_key(SimpleNamespace(current_piece=p,KICKS=board.KICKS)))
           for p in range(7)]
    kicks=np.ascontiguousarray([k for k,_ in pairs],dtype=np.int32)
    counts=np.ascontiguousarray([n for _,n in pairs],dtype=np.int32)
    corners=np.ascontiguousarray([TSPIN_CHECK[r] for r in (0,90,180,270)],dtype=np.int32)
    rule=board.rules
    attacks=np.ascontiguousarray([*rule.regular,*rule.full_spin,*rule.mini_spin,*rule.combo,
                                 rule.b2b_bonus,rule.perfect_clear],dtype=np.int32)
    rule_vec=np.ascontiguousarray(rule.vector(),dtype=np.float64)
    return shapes,kicks,counts,corners,attacks,rule_vec


def sampled_bags(remaining,count,seed,scenarios):
    """Same CPython shuffle sequence for integer seeds representable in 64 bits."""
    mask=sum(1<<p for p in remaining)
    seeds=np.array([abs(seed+i) for i in range(scenarios)],dtype=np.uint64)
    bags=np.empty((scenarios,count),dtype=np.int32)
    if _configure().tetris_public_bags(mask,_ptr(seeds,LP),scenarios,count,_ptr(bags,IP)):
        raise RuntimeError('Native public-bag sampling failed')
    return bags


def _last(value):
    return 2 if value=='rotate' else 1 if value in ('move','other') else 0


def choose_full(board,entries,model,tracker,device,depth,root_width,scenarios,seed,*,
                simulations,exploration,temperature,widen_k,widen_alpha,time_limit_ms,root_backup,
                batch_size,cache,guard,allow_soft_drop,measure_coverage):
    started=time.perf_counter()
    if cache.native_session is None:cache.native_session=Session()
    session=cache.native_session
    shapes,kicks,counts,corners,attacks,rule_vec=_tables(board)
    sc=scalar_features(board.observation_version)
    live=board.board
    packed=live if isinstance(live,PackedBoard) else PackedBoard.from_dense(live)
    rows=packed.rows.copy();hidden_clear=not rows[:2].any()
    root_dedup=native.v12_enabled('dedup') and hidden_clear and board.last_move!='rotate'
    rows[:2]=0
    initial=np.array([board.current_piece,board.held_piece,*board.current_pos,board.current_rotation//90,
                      _last(board.last_move),board.hold_used,board.game_over,board.combo,board.back_to_back,
                      *board.queue,board.last_lines,{'No':0,'T Mini':1,'T Full':2}[board.last_spin],board.last_attack],
                     dtype=np.int32)
    next_lock=getattr(board,'next_lock_clock',None)
    if next_lock is None:next_lock=board.clock+1/board.placement_rate
    clocks=np.array([board.clock,board.placement_rate,next_lock],dtype=np.float64)
    pending=np.array([p.lines for p in board.pending],dtype=np.int32)
    due=np.array([p.due for p in board.pending],dtype=np.float64)
    # Preserve the public seven-bag scenario distribution and seeds used by
    # the Python reference. No hypothetical state or private bag is read.
    bag_count=2*(depth+2)+7
    bags=sampled_bags(tracker.remaining,bag_count,seed,scenarios)
    seeds=np.array([(seed+i+90000)&((1<<64)-1) for i in range(scenarios)],dtype=np.uint64)
    actions=[];paths=bytearray();offsets=[0]
    for (pos,rot,held,last),(_,sequence) in entries:
        if not sequence:raise ValueError('Root action requires a movement witness')
        actions.append((*pos,rot//90,int(held),_last(last)))
        paths.extend(''.join(sequence).encode('ascii'));offsets.append(len(paths))
    actions=np.ascontiguousarray(actions,dtype=np.int32)
    paths=np.frombuffer(bytes(paths),dtype=np.uint8)
    offsets=np.array(offsets,dtype=np.int32)
    root_boards=np.ascontiguousarray([v[0][0] for _,v in entries],dtype=np.uint8)
    root_scalars=np.array([v[0][1] for _,v in entries],dtype=np.float32,order='C')
    root_scalars[:,20:23]=0
    root_actions=np.ascontiguousarray([v[0][2] for _,v in entries],dtype=np.float32)
    if root_boards.shape!=(len(entries),20,10) or root_scalars.shape!=(len(entries),sc) or root_actions.shape!=(len(entries),5):
        raise ValueError('Unsupported native root observation shape')
    config=Config(
        _ptr(shapes,IP),_ptr(kicks,IP),_ptr(counts,IP),_ptr(corners,IP),_ptr(attacks,IP),_ptr(rule_vec,DP),
        board.observation_version,sc,board.MAX_DEPTH,int(allow_soft_drop),int(root_dedup),
        int(native.v12_enabled('dedup')),int(native.v12_enabled('geometry')),int(native.v13_enabled('graph')),1,1,int(measure_coverage),
        board.rules.receive_cap,int(board.rules.block_on_clear),
        board.garbage_queue[0] if board.garbage_queue else 0,sum(board.garbage_queue[1:]),
        depth,root_width,scenarios,simulations,batch_size,int(root_backup=='mean'),
        int(native.reroot_enabled()),int(hidden_clear),
        board.recovery_weight,board.rules.messiness,exploration,temperature,widen_k,widen_alpha,
        0. if time_limit_ms is None else max(.000001,time_limit_ms-(time.perf_counter()-started)*1000.))
    failure=[]
    # Native core owns batching, input identity, ordering and all policy
    # decisions. The callback only runs the existing PyTorch evaluator.
    @EVAL
    def evaluate(_,b,s,a,n,scalars,out):
        try:
            bv=np.ctypeslib.as_array(b,shape=(n*200,)).reshape(n,20,10)
            sv=np.ctypeslib.as_array(s,shape=(n*scalars,)).reshape(n,scalars)
            av=np.ctypeslib.as_array(a,shape=(n*5,)).reshape(n,5)
            if getattr(model,'architecture',None) in ('combined_pruned_v1','champion_residual_v2'):
                import torch
                with torch.inference_mode():
                    bt=torch.as_tensor(bv,dtype=torch.float32,device=device).unsqueeze(1)
                    st=torch.as_tensor(sv,dtype=torch.float32,device=device)
                    at=torch.as_tensor(av,dtype=torch.float32,device=device)
                    q=model(bt,st,at).reshape(-1).cpu().numpy()
            else:
                q=model.batch_predict(list(zip(bv,sv,av)),device)
            q=np.asarray(q,dtype=np.float64).reshape(-1)
            if len(q)!=n or not np.isfinite(q).all():raise FloatingPointError('Invalid native MCTS Q-values')
            np.ctypeslib.as_array(out,shape=(n,))[:]=q
            return 0
        except BaseException as exc:
            failure.append(exc);return -1
    @GUARD
    def check(_):
        try:
            guard();return 0
        except BaseException as exc:
            failure.append(exc);return -1
    stop=check if guard is not None else GUARD()
    cap=min(root_width,len(entries));st=Stats()
    roots=np.empty(cap,dtype=np.int32);q=np.empty(len(entries),dtype=np.float64)
    scores=np.empty(cap,dtype=np.float64)
    result=(Result*(cap*scenarios*simulations))()
    status=session.lib.tetris_full_search(
        session.handle,ct.byref(config),_ptr(rows,RP),_ptr(initial,IP),_ptr(clocks,DP),
        _ptr(pending,IP),_ptr(due,DP),len(pending),_ptr(bags,IP),bag_count,_ptr(seeds,LP),
        _ptr(actions,IP),_ptr(paths,UP),_ptr(offsets,IP),len(entries),_ptr(root_boards,UP),
        _ptr(root_scalars,FP),_ptr(root_actions,FP),evaluate,stop,None,ct.byref(st),
        _ptr(roots,IP),_ptr(q,DP),_ptr(scores,DP),result)
    if status:
        cache.native_session=None
        if failure:raise failure[0]
        raise RuntimeError(f'Full native MCTS failed (status {status}); use TETRIS_FULL_NATIVE=0 for reference')
    roots=roots[:st.root_count].tolist()
    details=[];score_list=[]
    if st.complete:
        score_list=scores[:st.root_count].tolist()
        # Reporting only: the native core already selected the winning root.
        def as_dict(r):
            return dict(value=r.value,placements=r.placements,generated=r.generated,tsd=bool(r.tsd),survived=bool(r.survived))
        stride=st.root_count*scenarios
        for i,index in enumerate(roots):
            runs=[[result[r*stride+i*scenarios+j] for r in range(st.complete)] for j in range(scenarios)]
            best=[max(group,key=lambda r:r.value) for group in runs]
            vals=[max(r.value for r in group) if root_backup=='max' else sum(r.value for r in group)/len(group) for group in runs]
            details.append(dict(index=index,scenario_best=[as_dict(r) for r in best],scenario_values=vals))
    report={name:getattr(st,name) for name,_ in Stats._fields_
            if name not in ('complete','root_count','baseline','selected')}
    report.update(method='mcts',implementation='native_full',baseline=st.baseline,roots=roots,scores=score_list,
        root_details=details,depth=depth,scenarios=scenarios,completed_rounds=st.complete,
        requested_rounds=simulations,completed_rollouts=st.complete*st.root_count*scenarios,
        selected_q=float(q[st.selected]),root_backup=root_backup,cache_hits=0,
        elapsed_ms=(time.perf_counter()-started)*1000.,
        opponent_assumption='no_new_actions',observation_adapter='mask_opponent_summaries',
        root_pending_lines=sum(p.lines for p in board.pending),root_clock=board.clock)
    return st.selected,report

def probe(board,allow_soft_drop=True,*,root_paths=False,include_hold=True):
    """Native candidate adapter. Root enumeration preserves movement witnesses."""
    shapes,kicks,counts,corners,attacks,rule_vec=_tables(board)
    sc=scalar_features(board.observation_version)
    rows=(board.board if isinstance(board.board,PackedBoard) else PackedBoard.from_dense(board.board)).rows
    init=np.array([board.current_piece,board.held_piece,*board.current_pos,board.current_rotation//90,
                   _last(board.last_move),board.hold_used,board.game_over,board.combo,board.back_to_back,
                   *board.queue,board.last_lines,{'No':0,'T Mini':1,'T Full':2}[board.last_spin],board.last_attack],np.int32)
    next_lock=getattr(board,'next_lock_clock',None)
    if next_lock is None:next_lock=board.clock+1/board.placement_rate
    clocks=np.array([board.clock,board.placement_rate,next_lock,board.opponent_height,
                     board.opponent_pending,board.opponent_rate],np.float64)
    pending=np.array([p.lines for p in board.pending],np.int32)
    due=np.array([p.due for p in board.pending],np.float64)
    # A root hold branch uses the public queue. The placeholder tail is
    # not encoded into any observation and no private live bag is read.
    bag=np.array([0,0] if root_paths else board.bag[:39],np.int32)
    if len(bag)<2:raise ValueError('Probe requires a sampled continuation')
    config=Config(_ptr(shapes,IP),_ptr(kicks,IP),_ptr(counts,IP),_ptr(corners,IP),_ptr(attacks,IP),_ptr(rule_vec,DP),
                  board.observation_version,sc,board.MAX_DEPTH,int(allow_soft_drop),0,
                  int(not root_paths and native.v12_enabled('dedup')),int(native.v12_enabled('geometry')),1,1,1,0,
                  board.rules.receive_cap,int(board.rules.block_on_clear),
                  board.garbage_queue[0] if board.garbage_queue else 0,sum(board.garbage_queue[1:]),
                  1,1,1,1,0,0,0,0,board.recovery_weight,board.rules.messiness,.8,.15,2.,.5,0.)
    cap=2*12*13*64
    meta=np.empty((cap,5),np.int32);boards=np.empty((cap,20,10),np.uint8)
    scalars=np.empty((cap,sc),np.float32);features=np.empty((cap,5),np.float32)
    path_cap=cap*(22+16+board.MAX_DEPTH*5) if root_paths else 0
    paths=np.empty(max(1,path_cap),np.uint8);offsets=np.empty(cap+1,np.int32)
    n=_configure().tetris_full_probe(ct.byref(config),_ptr(rows,RP),_ptr(init,IP),_ptr(clocks,DP),
             _ptr(pending,IP),_ptr(due,DP),len(pending),_ptr(bag,IP),len(bag),
             _ptr(meta,IP),_ptr(boards,UP),_ptr(scalars,FP),_ptr(features,FP),cap,
             int(root_paths),int(include_hold),_ptr(paths,UP),path_cap,_ptr(offsets,IP))
    if n<0:raise RuntimeError(f'Native candidate probe failed ({n})')
    if root_paths:
        # Match the public dictionary API and independent observation buffers
        # expected by replay, evaluators and movement clients.
        return {((int(x),int(y)),int(r)*90,bool(h),('','other','rotate')[int(last)]):
                ((boards[i].copy(),scalars[i].copy(),features[i].copy()),
                 list(paths[offsets[i]:offsets[i+1]].tobytes().decode('ascii')))
                for i,(x,y,r,h,last) in enumerate(meta[:n])}
    return [(((int(x),int(y)),int(r)*90,bool(h),('','other','rotate')[int(last)]),
             (boards[i].copy(),scalars[i].copy(),features[i].copy())) for i,(x,y,r,h,last) in enumerate(meta[:n])]
