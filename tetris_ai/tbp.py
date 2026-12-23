"""TBP MVP bridge for offline benchmarks. No private bag or live client access."""
import itertools
import json
import queue
import subprocess
import threading
import time
import numpy as np
from .tetris import TETROMINOS
from .dynamic_policy import legal_moves

PIECES='ITLJZSO'
ORIENTATIONS=('north','east','south','west')
SPINS={'No':'none','T Mini':'mini','T Full':'full'}
# Offsets from simulator top-left origin to TBP integer rotation center.
I_CENTERS=((1,1),(2,1),(2,2),(1,2))
O_CENTERS=((1,1),(1,0),(2,0),(2,1))

def piece_for(b,action):
    return (b.held_piece if b.held_piece!=-1 else b.queue[0]) if action[2] else b.current_piece

def representable(b,action):
    return not action[2] or piece_for(b,action)!=b.current_piece

def cells_for_move(move):
    loc=move['location'];p=PIECES.index(loc['type']);r=ORIENTATIONS.index(loc['orientation'])
    x,y=loc['x'],loc['y']
    if type(x) is not int or type(y) is not int:raise ValueError('Noninteger TBP position')
    if p==6:
        dx,dy=O_CENTERS[r];shape=TETROMINOS[p][0]
    else:
        dx,dy=I_CENTERS[r] if p==0 else (1,1);shape=TETROMINOS[p][90*r]
    return p,frozenset((x+u-dx,y-v+dy) for u,v in shape)

def encode_move(b,action):
    (x,y),rot,_,last=action;p=piece_for(b,action);r=rot//90
    if not representable(b,action):raise ValueError('TBP cannot encode same-piece hold')
    if p==6:r=0
    dx,dy=I_CENTERS[r] if p==0 else O_CENTERS[r] if p==6 else (1,1)
    spin=b.check_t_spin(b.board,(x,y),rot,p,last)
    return dict(location=dict(type=PIECES[p],orientation=ORIENTATIONS[r],x=int(x+dx),y=int(b.BOARD_HEIGHT-1-y-dy)),spin=SPINS[spin])

def move_key(move):
    p,cells=cells_for_move(move)
    spin=move['spin']
    if spin not in SPINS.values():raise ValueError('Unknown TBP spin')
    # T rotation identity affects SRS reachability; symmetric I/S/Z/O
    # rotations may use different origins for identical occupied cells.
    r=move['location']['orientation'] if p==1 else None
    return p,cells,spin,r

def resolve_move(b,suggestions,moves=None):
    moves=legal_moves(b) if moves is None else moves
    index={}
    for action,seq in moves:
        if representable(b,action):
            index.setdefault(move_key(encode_move(b,action)),(action,seq))
    rejected=0
    for move in suggestions:
        try:k=move_key(move)
        except (ValueError,KeyError,TypeError,AttributeError):rejected+=1;continue
        if k in index:return move,index[k],rejected
        rejected+=1
    return None,None,rejected

def start_message(b):
    dense=np.asarray(b.board)
    if dense.shape!=(22,10):raise ValueError('Expected 22x10 simulator board')
    return dict(type='start',hold=None if b.held_piece==-1 else PIECES[b.held_piece],
        queue=[PIECES[p] for p in [b.current_piece,*b.queue]],combo=b.combo+1,
        back_to_back=bool(b.back_to_back),
        board=[[('G' if v else None) for v in row] for row in dense[::-1]]+[[None]*10 for _ in range(18)])

def after_geometry(b,action):
    """Predict only the lock and clears, not private draws or garbage."""
    p=piece_for(b,action);(x,y),r,h,last=action
    dense=np.asarray(b.board).copy()
    for dx,dy in TETROMINOS[p][r]:dense[y+dy,x+dx]=1
    cleared=dense.all(axis=1)
    dense=np.concatenate((np.zeros((int(cleared.sum()),10),dtype=dense.dtype),dense[~cleared]))
    return dense.tolist()

def possible_bags(stream):
    """Possible remaining public-bag sets for an unknown initial phase."""
    allp=frozenset(range(7))
    states={frozenset(c) for n in range(1,8) for c in itertools.combinations(allp,n)}
    for p in stream:
        states={((s or allp)-{p}) for s in states if p in (s or allp)}
        if not states:raise ValueError('Stream incompatible with seven-bag')
    return states

class TBPError(RuntimeError):pass

class Process:
    """Bounded waits and strict JSON stdout; stderr goes to a separate log."""
    def __init__(self,argv,stderr,timeout=30.,cwd=None):
        self.timeout=timeout;self.inbox=queue.Queue();self.stderr=open(stderr,'ab')
        self.proc=None
        try:
            self.proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.stderr,text=True,encoding='utf-8',bufsize=1,cwd=cwd,shell=False)
            self.reader=threading.Thread(target=self._read,daemon=True);self.reader.start()
            self.info=self.receive('info')
            self.send(dict(type='rules'));self.receive('ready')
        except BaseException:self.close();raise

    def _read(self):
        try:
            for line in self.proc.stdout:self.inbox.put(line)
        finally:self.inbox.put(None)

    def send(self,msg):
        try:self.proc.stdin.write(json.dumps(msg,separators=(',',':'))+'\n');self.proc.stdin.flush()
        except (OSError,ValueError) as e:raise TBPError('TBP send failed') from e

    def receive(self,kind):
        deadline=time.monotonic()+self.timeout
        while True:
            try:line=self.inbox.get(timeout=max(0,deadline-time.monotonic()))
            except queue.Empty:raise TBPError('TBP timeout waiting for '+kind) from None
            if line is None:raise TBPError('TBP engine exited waiting for '+kind)
            try:msg=json.loads(line)
            except ValueError:raise TBPError('Non-JSON TBP stdout: '+line[:200]) from None
            if not isinstance(msg,dict):raise TBPError('Invalid TBP message')
            if msg.get('type')=='error':raise TBPError(str(msg))
            if msg.get('type')==kind:return msg
            if time.monotonic()>=deadline:raise TBPError('TBP timeout waiting for '+kind)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:self.send(dict(type='quit'));self.proc.wait(timeout=2)
            except (TBPError,subprocess.TimeoutExpired):
                self.proc.kill();self.proc.wait()
            for f in (self.proc.stdin,self.proc.stdout):
                if f:f.close()
        self.stderr.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class Client:
    """Keep engine tree on unchanged geometry; restart calculation on garbage."""
    def __init__(self,process,think_ms=0.):
        self.process=process;self.think_ms=think_ms;self.active=False;self.expected=None
        self.resets=0;self.rejected=0;self.forfeits=0;self.requests=0

    def pick(self,b,moves):
        msg=start_message(b)
        if self.expected is not None:
            geometry,hold,tail,combo,b2b=self.expected
            actual=msg['queue']
            if msg['board'][:22]==geometry[::-1] and False:pass
            # Compare occupancy, not colors. TBP has no garbage update.
            same=(np.array_equal(np.asarray(b.board),geometry) and msg['hold']==hold
                  and actual[:len(tail)]==tail and msg['combo']==combo and msg['back_to_back']==b2b)
            if same:
                for p in actual[len(tail):]:self.process.send(dict(type='new_piece',piece=p))
            else:
                self.process.send(dict(type='stop'));self.active=False;self.resets+=1
        if not self.active:self.process.send(msg);self.active=True
        if self.think_ms:time.sleep(self.think_ms/1000.)
        self.process.send(dict(type='suggest'));self.requests+=1
        response=self.process.receive('suggestion')
        suggestions=response.get('moves')
        if not isinstance(suggestions,list):raise TBPError('Invalid suggestion list')
        move,result,rejected=resolve_move(b,suggestions,moves);self.rejected+=rejected
        if result is None:self.forfeits+=1;return None
        action,_=result;h=action[2];draws=1+int(h and b.held_piece==-1)
        geom=after_geometry(b,action);lines=int((np.asarray(b.board).sum()+4-np.asarray(geom).sum())//10)
        spin=move['spin'];combo=msg['combo']+1 if lines else 0
        b2b=(lines==4 or spin!='none') if lines else msg['back_to_back']
        self.expected=(geom,PIECES[b.current_piece] if h else msg['hold'],msg['queue'][draws:],combo,b2b)
        self.process.send(dict(type='play',move=move))
        return result

    def stop(self):
        if self.active:self.process.send(dict(type='stop'))
        self.active=False;self.expected=None
