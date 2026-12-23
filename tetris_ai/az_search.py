"""ABI 9 dynamic policy/value PUCT. Native owns tree, chance and backups."""
import ctypes as ct
from dataclasses import asdict
import time

import numpy as np
import torch

from . import native_search as native
from .dynamic_policy import encode_position, legal_moves, pack_batch, last_class
from .native_full_search import Config, _tables, _ptr, supports, I,D,P,IP,DP,RP,UP
from .packed_board import PackedBoard
from .az_value import base_values
from .az_guidance import mix_prior

EVAL=ct.CFUNCTYPE(I,P,I,RP,IP,DP,IP,IP,DP,IP,IP,DP,DP)


class Report(ct.Structure):
    _fields_=[(x,I) for x in ('completed expanded batches graph_hits chance_samples chance_outcomes '
                            'reroot_match reused retained selected').split()]+[('value',D)]


def configure():
    lib=native._load()
    if lib is None:raise RuntimeError('Build native search ABI 9 first')
    lib.tetris_az_session_create.argtypes=[];lib.tetris_az_session_create.restype=P
    lib.tetris_az_session_destroy.argtypes=[P];lib.tetris_az_session_destroy.restype=None
    lib.tetris_az_search.argtypes=[P,ct.POINTER(Config),RP,IP,DP,IP,DP,I,I,IP,UP,IP,I,
        ct.c_uint64,I,I,I,D,D,D,D,D,D,EVAL,P,ct.POINTER(Report),IP,DP]
    lib.tetris_az_search.restype=I
    return lib


class Session:
    """Per-seat, frozen-policy session. No cache survives a parameter update."""
    def __init__(self):
        self.lib=configure();self.handle=self.lib.tetris_az_session_create();self.stamp=None
        if not self.handle:raise MemoryError('Cannot allocate V2 search session')

    def bind(self,model):
        stamp=(id(model),model.canonicalize,tuple((p.data_ptr(),p._version,str(p.device)) for p in model.parameters()))
        if self.stamp is not None and stamp!=self.stamp:
            self.close();self.handle=self.lib.tetris_az_session_create()
            if not self.handle:raise MemoryError('Cannot reset V2 search session')
        self.stamp=stamp

    def close(self):
        if getattr(self,'handle',None):
            self.lib.tetris_az_session_destroy(self.handle);self.handle=None
        self.stamp=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):self.close()


def choose(board,tracker,model,session,*,moves=None,seed=0,depth=7,simulations=64,batch=8,
           cpuct=4.,widen_k=6.,widen_alpha=.5,noise=.0,noise_alpha=.15,temperature=0.,
           value_mode='network',value_scale=1.,value_bias=0.,
           guide=None,guide_weight=0.,fresh_root=False):
    """Return original legal move, visits aligned to moves, and diagnostics.

    Chance outcomes are newly observed public queues and actual sampled garbage.
    No future opponent actions within imagined search; real battle supplies them.
    """
    if (not supports(board) or board.observation_version!=4 or model.observation_version!=4
            or board.recovery_weight!=model.recovery_weight or model.training
            or board.game_over or tracker.queue!=list(board.queue)
            or not set(tracker.remaining)<=set(range(7)) or board.garbage_queue):
        raise ValueError('V2 search requires live standard v4 board, empty legacy garbage queue, matching eval model and public tracker')
    if value_mode not in ('network','heuristic','zero') or not np.isfinite([value_scale,value_bias]).all() or value_scale<=0:
        raise ValueError('Invalid leaf value calibration')
    started=time.perf_counter()
    moves=legal_moves(board) if moves is None else list(moves)
    if not moves:raise ValueError('No legal placements')
    if not np.isfinite(guide_weight) or not 0<=guide_weight<=1 or (guide_weight and guide is None):
        raise ValueError('Invalid root guidance configuration')
    # ABI 9 caches node priors, including previously internal nodes. A
    # root-only override must never reuse an unmodified internal prior.
    # Use fresh sessions for BOTH guided and matched control experiments.
    expert=guide.prior(board,moves) if guide_weight else None
    root_pending=expert is not None
    az_best=expert_best=None
    target_mode=getattr(model,'value_target_mode','base')
    calibration=(value_mode,float(value_scale),float(value_bias),target_mode)
    if fresh_root or guide_weight or getattr(session,'calibration',None)!=calibration:
        session.close();session.handle=session.lib.tetris_az_session_create()
        if not session.handle:raise MemoryError('Cannot reset calibrated search session')
        session.calibration=calibration
    session.bind(model)
    shapes,kicks,counts,corners,attacks,rule_vec=_tables(board)
    config=Config(shapes=_ptr(shapes,IP),kicks=_ptr(kicks,IP),counts=_ptr(counts,IP),
        corners=_ptr(corners,IP),attacks=_ptr(attacks,IP),rule_vec=_ptr(rule_vec,DP),
        version=4,scalar_count=52,max_depth=board.MAX_DEPTH,soft=1,graph=1,
        cap=board.rules.receive_cap,block=int(board.rules.block_on_clear),
        garbage=board.garbage_queue[0] if board.garbage_queue else 0,
        garbage_total=sum(board.garbage_queue[1:]),recovery=board.recovery_weight,
        messiness=board.rules.messiness,reroot=1)
    rows=(board.board if isinstance(board.board,PackedBoard) else PackedBoard.from_dense(board.board)).rows
    spin={'No':0,'T Mini':1,'T Full':2}
    initial=np.array([board.current_piece,board.held_piece,*board.current_pos,board.current_rotation//90,
                      last_class(board.last_move),board.hold_used,board.game_over,board.combo,board.back_to_back,
                      *board.queue,board.last_lines,spin[board.last_spin],board.last_attack],np.int32)
    clocks=np.array([board.clock,board.placement_rate],np.float64)
    pending=np.array([p.lines for p in board.pending],np.int32)
    due=np.array([p.due for p in board.pending],np.float64)
    mask=sum(1<<p for p in tracker.remaining)
    actions=[];paths=bytearray();offsets=[0]
    for (pos,r,h,last),seq in moves:
        if not seq:raise ValueError('Root witness missing')
        actions.append((*pos,r//90,int(h),last_class(last)))
        paths.extend(''.join(seq).encode('ascii'));offsets.append(len(paths))
    actions=np.ascontiguousarray(actions,np.int32);paths=np.frombuffer(bytes(paths),np.uint8)
    offsets=np.asarray(offsets,np.int32)
    rules=asdict(board.rules);garbage=list(board.garbage_queue)
    device=next(model.parameters()).device
    failure=[];inference_ms=0.
    @EVAL
    def evaluate(_,n,b,m,c,po,pl,pd,ao,a,outp,outv):
        nonlocal inference_ms,root_pending,az_best,expert_best
        tick=time.perf_counter()
        try:
            masks=np.ctypeslib.as_array(b,shape=(n*22,)).reshape(n,22)
            dense=((masks[:,:,None]>>np.arange(10,dtype=np.uint16))&1).astype(np.uint8)
            meta=np.ctypeslib.as_array(m,shape=(n*19,)).reshape(n,19)
            clock=np.ctypeslib.as_array(c,shape=(n*2,)).reshape(n,2)
            ps=np.ctypeslib.as_array(po,shape=(n+1,))
            ls=np.ctypeslib.as_array(pl,shape=(int(ps[-1]),)) if ps[-1] else []
            ds=np.ctypeslib.as_array(pd,shape=(int(ps[-1]),)) if ps[-1] else []
            ac=np.ctypeslib.as_array(ao,shape=(n+1,))
            raw=np.ctypeslib.as_array(a,shape=(int(ac[-1])*5,)).reshape(-1,5)
            encoded=[]
            for j in range(n):
                x=meta[j]
                s=dict(current=int(x[0]),hold=int(x[1]),pose=x[2:4].tolist(),rotation=int(x[4])*90,
                    last_move=('','other','rotate')[x[5]],hold_used=bool(x[6]),combo=int(x[8]),b2b=int(x[9]),
                    queue=x[10:15].tolist(),last_lines=int(x[15]),last_spin=('No','T Mini','T Full')[x[16]],
                    last_attack=int(x[17]),bag_remaining=[i for i in range(7) if x[18]&(1<<i)],
                    clock=float(clock[j,0]),rate=float(clock[j,1]),
                    pending=[[int(ls[k]),float(ds[k])] for k in range(ps[j],ps[j+1])],
                    rules=rules,garbage_queue=garbage,recovery_weight=board.recovery_weight,observation_version=4)
                acts=[((int(x),int(y)),int(r)*90,bool(h),('','other','rotate')[l])
                      for x,y,r,h,l in raw[ac[j]:ac[j+1]]]
                encoded.append(encode_position(dense[j],s,acts,model.canonicalize))
            tensors,lengths=pack_batch(encoded,device)
            with torch.inference_mode():
                logits,values=model(*tensors)
                flat=logits.detach().cpu().numpy().astype(np.float64)
                v=values.detach().cpu().numpy().astype(np.float64)
            if value_mode=='network':v=base_values(v,dense,model.recovery_weight,target_mode)
            if value_mode=='heuristic':
                visible=dense[:,2:,:].astype(bool)
                heights=np.where(visible.any(axis=1),20-visible.argmax(axis=1),0)
                holes=(np.maximum.accumulate(visible,axis=1)&~visible).sum(axis=(1,2))
                v=-.20*holes-.10*heights.max(axis=1)-.025*np.abs(np.diff(heights,axis=1)).sum(axis=1)
            elif value_mode=='zero':v=np.zeros(n,np.float64)
            v=value_scale*v+value_bias
            for lo,hi in zip(ac[:-1],ac[1:]):
                p=flat[lo:hi];p[:]=np.exp(p-p.max());p/=p.sum()
            if root_pending:
                # Native run evaluates the freshly allocated root alone first.
                if n!=1 or not np.array_equal(raw,actions):raise RuntimeError('Unexpected first callback: root actions differ')
                az_best=int(flat.argmax());expert_best=int(expert.argmax())
                flat[:]=mix_prior(flat,expert,guide_weight)
                root_pending=False
            if not np.isfinite(flat).all() or not np.isfinite(v).all():raise FloatingPointError('Nonfinite V2 inference')
            np.ctypeslib.as_array(outp,shape=(len(flat),))[:]=flat
            np.ctypeslib.as_array(outv,shape=(n,))[:]=v
            return 0
        except BaseException as e:
            failure.append(e);return -1
        finally:inference_ms+=1000*(time.perf_counter()-tick)
    st=Report();visits=np.zeros(len(moves),np.int32);priors=np.zeros(len(moves),np.float64)
    status=session.lib.tetris_az_search(session.handle,ct.byref(config),_ptr(rows,RP),_ptr(initial,IP),
        _ptr(clocks,DP),_ptr(pending,IP),_ptr(due,DP),len(pending),mask,_ptr(actions,IP),_ptr(paths,UP),
        _ptr(offsets,IP),len(moves),seed&((1<<64)-1),depth,simulations,batch,cpuct,widen_k,widen_alpha,
        noise,noise_alpha,temperature,evaluate,None,ct.byref(st),_ptr(visits,IP),_ptr(priors,DP))
    if failure:raise failure[0]
    if root_pending:raise RuntimeError('Guided root evaluation was not called')
    if status or st.completed!=simulations or visits.sum()!=simulations or not 0<=st.selected<len(moves):
        raise RuntimeError(f'V2 native PUCT failed: status={status}, completed={st.completed}')
    report={k:getattr(st,k) for k,_ in Report._fields_}
    report.update(elapsed_ms=1000*(time.perf_counter()-started),inference_ms=inference_ms,
                  depth=depth,legal=len(moves),baseline=int(priors.argmax()),
                  chosen_prior=float(priors[st.selected]),visited_actions=int((visits>0).sum()),
                  root_value=float(st.value),guide_weight=float(guide_weight),
                  az_prior_best=az_best,expert_prior_best=expert_best,
                  overrides_both=(int(st.selected)!=az_best and int(st.selected)!=expert_best) if az_best is not None else None)
    return int(st.selected),moves,visits,report
