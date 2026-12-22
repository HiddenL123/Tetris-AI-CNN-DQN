"""Calibrated Windows pixel reader and opt-in feedback-controlled solo pilot."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import copy
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import math
import os
import random
from pathlib import Path
import sys
import tempfile
import time
import cv2
import numpy as np
from PIL import ImageGrab,Image
from external_clients.observation_timing import profiled,timed_call,timing_session
from external_clients.visual_client import DetectionError,RoundEnded,check_round_end,PIECE_NAMES,observe,environment,choose,read_queue,reconcile_advance,same_landing


CLIENTS={'jstris':'Jstris','tetrio':'TETR.IO'}


def check_client(window,client):
    import re
    if not re.match(r'^'+re.escape(CLIENTS[client])+r'(?:$|[\s|\u2013\u2014-])',window.strip(),re.I):
        raise DetectionError(f'Focus the {CLIENTS[client]} game window')


def check_stop(stop):
    if stop is not None and stop.is_set():raise DetectionError('Stopped from control panel')


def windows():
    if sys.platform!='win32':raise RuntimeError('This desktop adapter currently supports Windows only')
    user=ctypes.windll.user32
    user.GetForegroundWindow.restype=wintypes.HWND
    user.GetWindowTextW.argtypes=[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
    user.GetWindowRect.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.RECT)]
    try:user.SetProcessDPIAware()
    except OSError:pass
    return user


def title(user,hwnd):
    text=ctypes.create_unicode_buffer(512);user.GetWindowTextW(hwnd,text,512);return text.value


def geometry(user,hwnd):
    rect=wintypes.RECT()
    if not user.GetWindowRect(hwnd,ctypes.byref(rect)):raise DetectionError('Calibrated window no longer exists')
    return [rect.left,rect.top,rect.right,rect.bottom]


@profiled('desktop_capture')
def screenshot():
    from external_clients.capture_backend import grab_rgb
    return grab_rgb()


@profiled('masked_capture')
def diagnostic_screenshot(config,user,hwnd):
    """Return a redacted frame only when the calibrated window is in focus."""
    from external_clients.screenshot_privacy import mask_screenshot

    def validate():
        if user.GetForegroundWindow()!=hwnd:
            raise DetectionError('Screenshot withheld: game lost focus')
        check_client(title(user,hwnd),config.get('client','jstris'))
        if geometry(user,hwnd)!=config['window_rect']:
            raise DetectionError('Screenshot withheld: window moved/resized')

    validate()
    raw=screenshot()
    validate()
    return mask_screenshot(raw,config)


def calibration_guides(display,config,scale):
    """Previously accepted boxes only; never alter captured pixels."""
    guided=display.copy()
    for name in ['board','hold',*[f'queue{i}' for i in range(5)],'garbage_meter','opponent_board']:
        if name not in config:continue
        x,y,w,h=[round(v*scale) for v in config[name]]
        cv2.rectangle(guided,(x,y),(x+w,y+h),(160,220,120),1)
        label='next '+str(int(name[5:])+1) if name.startswith('queue') else name
        cv2.putText(guided,label,(x,max(12,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(160,220,120),1,cv2.LINE_AA)
    return guided


def selection_grid(display,rect,columns,rows):
    """Grid follows the current selection, with no marks outside its bounds."""
    x,y,w,h=rect;overlay=display.copy()
    if w<1 or h<1:return overlay
    for col in range(1,columns):
        xx=x+round(col*w/columns)
        cv2.line(overlay,(xx,y),(xx,y+h),(220,220,220),1)
    for row in range(1,rows):
        yy=y+round(row*h/rows)
        cv2.line(overlay,(x,yy),(x+w,yy),(220,220,220),1)
    result=cv2.addWeighted(display,.65,overlay,.35,0)
    cv2.rectangle(result,(x,y),(x+w,y+h),(100,220,255),1)
    return result


def select_calibration_rect(name,display,stop=None,default=None,optional=False):
    window='Calibration - '+name+' | drag / Enter keep / C clear / Esc cancel'
    start=None;end=None;dragging=False
    cleared=False
    def mouse(event,x,y,flags,param):
        nonlocal start,end,dragging,cleared
        point=(max(0,min(x,display.shape[1]-1)),max(0,min(y,display.shape[0]-1)))
        if event==cv2.EVENT_LBUTTONDOWN:start=end=point;dragging=True;cleared=False
        elif event==cv2.EVENT_MOUSEMOVE and dragging:end=point
        elif event==cv2.EVENT_LBUTTONUP and dragging:end=point;dragging=False
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window,mouse)
    columns,rows=(10,20) if name in ('board','opponent_board') else ((1,20) if name=='garbage_meter' else (4,2))
    try:
        while True:
            check_stop(stop)
            rect=(default if default is not None and not cleared else (0,0,0,0)) if start is None else (min(start[0],end[0]),min(start[1],end[1]),abs(end[0]-start[0]),abs(end[1]-start[1]))
            cv2.imshow(window,selection_grid(display,rect,columns,rows))
            key=cv2.waitKey(20)&0xff
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:return None
            if key in (ord('c'),ord('C')):start=end=None;dragging=False;cleared=True
            elif key in (10,13,32) and not dragging:
                if start is None and default is not None and not cleared:return 'keep'
                if min(rect[2:])>=3:return rect
                if optional and start is None:return ()
    finally:cv2.destroyAllWindows()


def save_calibration(path,config):
    """Replace a completed calibration atomically; preserve the old file on failure."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix=path.name+'.',suffix='.tmp',delete=False) as f:
            temporary=Path(f.name)
            json.dump(config,f,indent=2)
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def calibrate(args):
    from external_clients.calibration_regions import REQUIRED,OPTIONAL,reusable_regions,valid_rect,meter_samples
    user=windows();previous={}
    if args.config.exists():
        previous=json.loads(args.config.read_text())
        print('Enter keeps existing valid selections; drag to replace. C then Enter removes an optional region.',flush=True)
    print(f'Focus {CLIENTS[args.client]} on the primary monitor. Capturing in 5 seconds.',flush=True)
    for _ in range(50):
        check_stop(args.stop)
        time.sleep(.1)
    hwnd=user.GetForegroundWindow()
    check_client(title(user,hwnd),args.client)
    image=screenshot();scale=min(1.,1400/image.shape[1],850/image.shape[0])
    display=cv2.resize(cv2.cvtColor(image,cv2.COLOR_RGB2BGR),None,fx=scale,fy=scale)
    config=dict(client=args.client,window_title=title(user,hwnd),window_rect=geometry(user,hwnd),screen_size=list(image.shape[:2]),
        mode='solo; solid standard colors; no ghost; five previews; empty initial board; gravity feedback',
        keys={'a':'LEFT','d':'RIGHT','s':'DOWN','q':'Z','e':'UP','c':'C',' ':'SPACE'},tap_seconds=.045,gap_seconds=.06)
    reusable=reusable_regions(previous,config)
    for key in ('keys','tap_seconds','gap_seconds'):
        if previous.get('client')==args.client and key in previous:config[key]=previous[key]
    config['keys'].setdefault('s','DOWN')
    if previous and not reusable:print('Geometry changed; redraw selections rather than reusing stale coordinates.',flush=True)
    try:
        for name in (*REQUIRED,*OPTIONAL):
            default=reusable.get(name)
            print('Select '+name+'; Enter keeps existing or skips optional, Esc cancels.',flush=True)
            if name=='garbage_meter':print('Select the full EMPTY vertical meter only; its current appearance is used as the reference. Skip if not empty.',flush=True)
            if name=='opponent_board':print('Optional read-only opponent board; exclude name and surrounding UI.',flush=True)
            guided=calibration_guides(display,config,scale)
            scaled=tuple(round(v*scale) for v in default) if default is not None else None
            rect=select_calibration_rect(name,guided,args.stop,default=scaled,optional=name in OPTIONAL)
            cv2.destroyAllWindows()
            if rect is None:raise DetectionError('Calibration cancelled')
            if rect=='keep':config[name]=default
            elif rect:config[name]=[int(round(v/scale)) for v in rect]
            if name in config and not valid_rect(config[name],config['screen_size']):raise DetectionError('Invalid calibration rectangle')
            if name=='garbage_meter' and name in config:
                if rect=='keep' and previous.get('garbage_meter_reference') is not None:
                    config['garbage_meter_reference']=previous['garbage_meter_reference']
                else:config['garbage_meter_reference']=meter_samples(image,config[name]).tolist()
        config['queue']=[config.pop(f'queue{i}') for i in range(5)]
        save_calibration(args.config,config)
        print('Saved',args.config,'\nNext run --inspect. No keys were sent.')
    finally:cv2.destroyAllWindows()


class Keyboard:
    def __init__(self,user,hwnd,config,stop=None):
        self.stop=stop
        self.debug_event=lambda *args,**kwargs:None
        self.user=user;self.hwnd=hwnd;self.config=config
        self.codes={'LEFT':0x25,'RIGHT':0x27,'UP':0x26,'DOWN':0x28,'SPACE':0x20,**{chr(x):x for x in range(65,91)}}
        required=('a','d','q','e','c',' ')+(('s',) if config.get('allow_soft_drop') else ())
        for key in required:
            if config['keys'].get(key) not in self.codes:raise ValueError('Unsupported configured key')
        if len({config['keys'][key] for key in required})!=len(required):
            raise ValueError('Movement keys must be distinct')
        if not .01<=config['tap_seconds']<=.1 or not .02<=config['gap_seconds']<=.3:
            raise ValueError('Key timing outside prototype bounds')
        class KEYBDINPUT(ctypes.Structure):
            _fields_=[('wVk',wintypes.WORD),('wScan',wintypes.WORD),('dwFlags',wintypes.DWORD),('time',wintypes.DWORD),('dwExtraInfo',ctypes.c_size_t)]
        class MOUSEINPUT(ctypes.Structure):
            _fields_=[('dx',wintypes.LONG),('dy',wintypes.LONG),('mouseData',wintypes.DWORD),('dwFlags',wintypes.DWORD),('time',wintypes.DWORD),('dwExtraInfo',ctypes.c_size_t)]
        class UNION(ctypes.Union):_fields_=[('ki',KEYBDINPUT),('mi',MOUSEINPUT)]
        class INPUT(ctypes.Structure):_fields_=[('type',wintypes.DWORD),('data',UNION)]
        self.INPUT=INPUT;self.KEYBDINPUT=KEYBDINPUT
        user.SendInput.argtypes=[wintypes.UINT,ctypes.POINTER(INPUT),ctypes.c_int]
        user.SendInput.restype=wintypes.UINT

    @profiled('focus_guard')
    def guard(self):
        check_stop(self.stop)
        if self.user.GetAsyncKeyState(0x78)&0x8000 or self.user.GetAsyncKeyState(0x1b)&0x8000:
            raise DetectionError('Stopped by F9/Escape')
        if self.user.GetForegroundWindow()!=self.hwnd:raise DetectionError('Focus changed; stopped')
        check_client(title(self.user,self.hwnd),self.config.get('client','jstris'))
        if geometry(self.user,self.hwnd)!=self.config['window_rect']:raise DetectionError('Window moved/resized; recalibrate')
        if any(self.user.GetAsyncKeyState(k)&0x8000 for k in (0x10,0x11,0x12,0x5b,0x5c)):
            raise DetectionError('Modifier key is held; stopped')

    @profiled('configured_wait')
    def wait(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:self.guard();time.sleep(.01)

    @profiled('key_transaction')
    def tap(self,key):
        self.debug_event('input_attempt', command=key)
        self.guard();code=self.codes[self.config['keys'][key]]
        def send(up):
            event=self.INPUT();event.type=1
            event.data.ki=self.KEYBDINPUT(code,0,(2 if up else 0)|(1 if code in (0x25,0x26,0x27,0x28) else 0),0,0)
            if self.user.SendInput(1,ctypes.byref(event),ctypes.sizeof(event))!=1:
                self.debug_event('input_rejected', command=key, phase='release' if up else 'press')
                raise OSError('Windows rejected keyboard input')
            self.debug_event('input_dispatched', command=key, phase='release' if up else 'press')
        try:send(False);self.wait(self.config['tap_seconds'])
        finally:send(True)
        self.wait(self.config['gap_seconds'])


@profiled('stable_observation')
def stable(config,locked,expected_piece,keyboard,timeout=3.,activity=None):
    deadline=time.monotonic()+timeout;previous=None;last_error='No stable observation'
    while time.monotonic()<deadline:
        keyboard.guard();image=screenshot()
        if list(image.shape[:2])!=config['screen_size']:raise DetectionError('Screen geometry changed; recalibrate')
        # An old result screen can remain while waiting for the fresh game.
        # Only treat a terminal overlay as session-ending after play begins.
        if expected_piece is not None:check_round_end(image,config)
        try:
            result=observe(image,config,locked,expected_piece)
            # Falling vertically is expected; require stable board/identity/queue,
            # not a stationary piece, and return the latest measured position.
            signature=(result.board.tobytes(),result.piece,result.origin[0],result.hold,result.queue,result.rotation)
            if signature==previous:return result
            previous=signature
        except DetectionError as error:
            previous=None;last_error=str(error)
            if activity:activity('Waiting for readable frame: '+last_error)
        timed_call('frame_poll_wait',time.sleep,.08)
    raise DetectionError(last_error)


def sample_timing(rng,pps,reaction_ms,jitter):
    """Local timing RNG; placement intervals never fall below the pace ceiling."""
    return (reaction_ms/1000.*rng.uniform(1.-jitter,1.+jitter),
            rng.uniform(1.,1.+jitter)/pps)


@profiled('lock_verification')
def wait_for_advance(config,previous,predicted,keyboard):
    """Never repeat a stale command: wait for an observed queue transition."""
    old_queue=tuple(previous.queue);signature=None;changed_at=None;announced=False
    started=time.monotonic();last_error='Waiting for a recognizable next state'
    unreadable_since=None
    while True:
        keyboard.guard();image=screenshot()
        if list(image.shape[:2])!=config['screen_size']:raise DetectionError('Screen geometry changed; recalibrate')
        check_round_end(image,config)
        try:
            queue=read_queue(image,config)
            unreadable_since=None
            if queue!=old_queue:
                if changed_at is None:changed_at=time.monotonic()
                result=reconcile_advance(image,config,previous,predicted)
                seen=result[0]
                key=(seen.board.tobytes(),seen.piece,seen.origin[0],seen.hold,seen.queue,result[1],result[2],seen.garbage_rows_received,seen.garbage_holes)
                if key==signature:return result
                signature=key
            else:signature=None;changed_at=None
        except DetectionError as error:
            signature=None;last_error=str(error)
            if unreadable_since is None:unreadable_since=time.monotonic()
            if time.monotonic()-unreadable_since>3.:raise
        if changed_at is not None and time.monotonic()-changed_at>3.:
            raise DetectionError(last_error)
        if not announced and time.monotonic()-started>3.:
            print('Waiting for queue change; no repeated keys. F9/Escape stops.',flush=True);announced=True
        timed_call('frame_poll_wait',time.sleep,.08)


@profiled('movement_observation')
def movement_frame(config,env,rotation,fallback,keyboard):
    # No taps while the renderer is between frames. Never retry a guard failure.
    for attempt in range(5):
        keyboard.guard()
        image=screenshot()
        if 'screen_size' in config and list(image.shape[:2])!=config['screen_size']:
            raise DetectionError('Screen geometry changed; recalibrate')
        check_round_end(image,config)
        try:
            if read_queue(image,config)!=tuple(env.queue):return None
            locked=np.asarray(env.board[2:])
            try:return observe(image,config,locked,env.current_piece,rotation)
            except DetectionError:
                if rotation==fallback:raise
                return observe(image,config,locked,env.current_piece,fallback)
        except DetectionError:
            if attempt==4:raise
            keyboard.wait(.025)


@profiled('movement')
def execute_observed(config,env,sequence,predicted,model,keyboard,report=None,drop_after=0.,metrics=None,audit=None,device='cpu'):
    """Refresh falling-piece pose before every tap; replan when the path drifts."""
    working=copy.deepcopy(env);remaining=list(sequence);replans=0;executed=[]
    fallback_rotation=working.current_rotation;fallback_last_move=working.last_move
    soft=bool(config.get('allow_soft_drop'))
    if not soft and 's' in remaining:raise DetectionError('Soft-drop execution is disabled')
    prior_pose=tuple(working.current_pos)
    if metrics is None:metrics={}
    metrics.update(fall_rows=0,model_replans=0)
    if soft:metrics.update(soft_drop_taps=0,soft_drop_rows_consumed=0,soft_drop_retries=0)
    hidden_since=None
    attempts=0
    while attempts<80:
        seen=movement_frame(config,env,working.current_rotation,fallback_rotation,keyboard)
        if seen is None:return predicted,True,replans,executed
        if seen.hold!=env.held_piece:raise DetectionError('Unexpected hold during movement')
        if report:report(seen)
        if seen.origin[1]==0 and seen.rotation==0:
            # A known queue identifies the piece, but not its hidden column.
            if executed:raise DetectionError('Lost visible piece during movement')
            if hidden_since is None:hidden_since=time.monotonic()
            if time.monotonic()-hidden_since>3:raise DetectionError('Spawn remained hidden')
            keyboard.wait(.04)
            continue
        if seen.origin!=tuple(working.current_pos) or seen.rotation!=working.current_rotation:
            x,y=working.current_pos
            vertical=(seen.rotation==working.current_rotation and seen.origin[0]==x and seen.origin[1]>y)
            missed_soft=(soft and executed and executed[-1]=='s'
                         and seen.rotation==working.current_rotation
                         and seen.origin==prior_pose and seen.origin[1]==y-1)
            if vertical:
                shape=working._get_rotated_piece(working.current_rotation)
                if not all(working.is_valid_position(shape,[x,row]) for row in range(y+1,seen.origin[1]+1)):
                    raise DetectionError('Observed fall crosses locked cells')
                rows=seen.origin[1]-y
                metrics['fall_rows']+=rows
                if soft:
                    # A single tap or natural gravity may descend several
                    # rows. Consume only the consecutive down commands that
                    # are already satisfied by the measured pose.
                    while rows and remaining and remaining[0]=='s':
                        remaining.pop(0);rows-=1
                        metrics['soft_drop_rows_consumed']+=1
            elif missed_soft:
                remaining.insert(0,'s')
                metrics['soft_drop_retries']+=1
                if metrics['soft_drop_retries']>8:
                    raise DetectionError('Soft drop did not reliably move the piece; check its key and speed')
            if seen.rotation!=working.current_rotation or (soft and not vertical and seen.origin==prior_pose):
                working.last_move=fallback_last_move
            working.current_pos=list(seen.origin);working.current_rotation=seen.rotation
            fallback_rotation=seen.rotation
            replans+=1
            if not (vertical or missed_soft) or not same_landing(working,remaining,predicted):
                attempts+=1
                metrics['model_replans']+=1
                _,remaining,predicted=choose(working,model,device=device,allow_hold=False,audit=audit,
                                             audit_stage='movement_replan',allow_soft_drop=soft)
                # Inference takes time. Re-read before sending any key.
                continue
        if not remaining:raise DetectionError('Movement plan ended without a lock')
        # Position early, but keep observing during the deliberate drop delay.
        delay=drop_after-time.monotonic()
        if remaining[0]==' ' and delay>0:
            keyboard.wait(min(.05,delay))
            continue
        attempts+=1
        key=remaining.pop(0)
        if key==' ':
            if soft and not same_landing(working,[' '],predicted):
                raise DetectionError('Measured pose does not reproduce planned lock/spin; stopped')
            keyboard.tap(key);executed.append(key)
            return predicted,False,replans,executed
        movement={'a':([-1,0],0),'d':([1,0],0),'q':([0,0],-90),'e':([0,0],90)}
        if soft:movement['s']=([0,1],0)
        if key not in movement:raise DetectionError('Unsupported movement command')
        fallback_rotation=working.current_rotation;fallback_last_move=working.last_move
        prior_pose=tuple(working.current_pos)
        if not working.move(*movement[key]):raise DetectionError('Movement is no longer reachable')
        keyboard.tap(key);executed.append(key)
        if key=='s':metrics['soft_drop_taps']+=1
    raise DetectionError('Gravity/input changes outpaced planning; stopped after bounded replanning')


def track_fall(config,env,keyboard,report,seconds):
    """Measure a single piece without input or guesses across queue changes."""
    start=time.monotonic()
    first=last=None
    while time.monotonic()-start<seconds:
        seen=movement_frame(config,env,0,0,keyboard)
        if seen is None:break
        if seen.hold!=env.held_piece or seen.origin[0]!=env.current_pos[0]:
            raise DetectionError('Hold or column changed during read-only tracking')
        sample=(time.monotonic(),seen.origin[1])
        if last and sample[1]<last[1]:raise DetectionError('Unexpected upward movement')
        if first is None:first=sample
        last=sample
        if report:report(seen)
        keyboard.wait(.05)
    if first is None or first==last:return None
    elapsed=last[0]-first[0]
    rows=last[1]-first[1]
    print(f'Observed fall of {rows} rows over {elapsed:.2f}s ({rows/elapsed:.2f} rows/s).')
    return dict(rows=rows,seconds=elapsed,rows_per_second=rows/elapsed)


def wait_for_session_window(user,config,client,stop,activity=None,timeout=30.):
    """Wait for the explicitly armed solo session's calibrated foreground.

    No keys, no window activation, no automatic restarts. Stop remains effective
    throughout initialization, and focus is still guarded during actual input.
    """
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        check_stop(stop)
        if any(user.GetAsyncKeyState(k)&0x8000 for k in (0x78,0x1b)):
            raise DetectionError('Stopped by F9/Escape')
        hwnd=user.GetForegroundWindow()
        try:
            check_client(title(user,hwnd),client)
            if geometry(user,hwnd)!=config['window_rect']:
                raise DetectionError('Window moved/resized; recalibrate')
            return hwnd
        except DetectionError as error:
            if activity:activity('Waiting for calibrated game: '+str(error))
        time.sleep(.08)
    raise DetectionError('Startup window wait expired; rearm for a new solo session')


def run(args):
    from external_clients.model_readiness import session_model
    activity=getattr(args,'activity',None) or (lambda message:None)
    debug_event=getattr(args,'debug_event',None)
    trace=debug_event or (lambda *a,**kw:None)
    if not math.isfinite(args.pps) or not 0<args.pps<=5:raise ValueError('--pps must be above0 and at most5')
    if not math.isfinite(args.reaction_ms) or not 0<=args.reaction_ms<=5000:raise ValueError('--reaction-ms must be between0 and5000')
    if not math.isfinite(args.timing_jitter) or not 0<=args.timing_jitter<=1:raise ValueError('--timing-jitter must be between0 and1')
    timing_rng=random.Random(args.timing_seed)
    user=windows();config=json.loads(args.config.read_text())
    if config.get('client','jstris')!=args.client:raise DetectionError('Wrong calibration profile for selected game')
    config['practice_garbage']=bool(getattr(args,'practice_garbage',False))
    if config['practice_garbage'] and args.client!='jstris':raise DetectionError('Practice garbage is currently supported only for Jstris')
    config['allow_soft_drop']=bool(getattr(args,'allow_soft_drop',False))
    if config['allow_soft_drop']:
        if args.client!='jstris':raise DetectionError('Soft-drop pilot is currently supported only for Jstris local practice')
        config['keys']['s']=getattr(args,'soft_drop_key',None) or config['keys'].get('s','DOWN')
    if not 1<=args.max_pieces:raise ValueError('Piece limit must be positive')
    from tetris_ai.adaptive_search import settings as adaptive_settings
    from tetris_ai.mcts_search import EvaluationCache
    from tetris_ai.bag_search import PublicBagTracker
    search_mode=getattr(args,'search_mode','greedy')
    if search_mode!='greedy' and args.client!='jstris':raise DetectionError('MCTS is supported only in fresh Jstris solo practice')
    if search_mode!='greedy' and len(config['queue'])!=5:raise DetectionError('MCTS requires exactly five calibrated preview slots')
    tracker=None; cache=EvaluationCache(128) if search_mode!='greedy' else None
    prepared=session_model(args,activity)
    model=prepared.model;device=prepared.device
    trace('model_ready', reused=getattr(args,'prepared_model',None) is not None, preparation_seconds=prepared.timings,device=device,threads=prepared.threads)
    from external_clients.client_paths import session_path
    out=args.output or session_path(args.client)
    out.mkdir(parents=True,exist_ok=False)
    print('Session folder',out,flush=True)
    start_on_focus=getattr(args,'start_on_focus',False)
    print(f'Start a fresh empty solo game. Focus {CLIENTS[args.client]}'+('. GUI session starts on focus.' if start_on_focus else ', then press F8.')+' F9/Escape aborts.',flush=True)
    print('PLAYBACK ENABLED' if args.play else 'READ ONLY: no keyboard input will be sent',flush=True)
    if config['practice_garbage']:
        print('Verified garbage insertion enabled for permitted local built-in-bot practice only. Public rooms are not supported.',flush=True)
    from tetris_ai import native_search
    trace('engine_config',**native_search.engine_config())
    trace('practice_options',practice_garbage=config['practice_garbage'],search_mode='soft_drop_enabled' if config['allow_soft_drop'] else 'hard_drop_only',capture_backend=getattr(args,'capture_backend','pillow'))
    print(f'Pace ceiling: {args.pps:g} pieces/s; observation delay: {args.reaction_ms:g} ms +/-{args.timing_jitter:.0%}. No catch-up bursts.',flush=True)
    if start_on_focus:
        activity('Waiting for calibrated solo game focus')
        hwnd=wait_for_session_window(user,config,args.client,args.stop,activity)
    else:
        activity('Waiting for F8')
        released=False
        while True:
            check_stop(args.stop)
            down=user.GetAsyncKeyState(0x77)&0x8000
            if released and down:break
            if not down:released=True
            if any(user.GetAsyncKeyState(k)&0x8000 for k in (0x78,0x1b)):return
            time.sleep(.05)
        hwnd=user.GetForegroundWindow()
    keyboard=Keyboard(user,hwnd,config,args.stop)
    keyboard.debug_event=trace
    locked=np.zeros((20,10),dtype=np.uint8);current=None;combo=-1;b2b=0;hold=-1;expected_queue=None
    started=time.monotonic();last_lock=None;last_seen=None
    try:
        for step in range(args.max_pieces):
            reaction_delay,placement_interval=sample_timing(timing_rng,args.pps,args.reaction_ms,args.timing_jitter)
            # wait_for_advance already validated two frames, including falling motion.
            activity('Synchronizing initial board' if last_seen is None else 'Verified board; preparing next placement')
            observation=last_seen if last_seen is not None else stable(config,locked,current,keyboard,timeout=12. if step==0 else 3.,activity=activity)
            if args.report:args.report(observation)
            if args.play:keyboard.wait(reaction_delay)
            if observation.hold!=hold:raise DetectionError('Unexpected hold; fresh empty game required')
            if expected_queue is not None and observation.queue[:len(expected_queue)]!=expected_queue:
                raise DetectionError('Preview shift mismatch')
            env=environment(observation,model,combo,b2b,time.monotonic()-started)
            env.placement_rate=args.pps
            activity('Planning placement')
            audit=(lambda kind,**data:debug_event(kind,step=step,**data)) if debug_event is not None else None
            planner=None;search_info={}
            if search_mode!='greedy':
                if tracker is None:
                    if step!=0:raise DetectionError('MCTS requires a fresh observed bag boundary')
                    try:tracker=PublicBagTracker(observation.piece,observation.queue)
                    except ValueError as error:raise DetectionError(str(error)) from error
                if tracker.queue!=list(observation.queue):raise DetectionError('Public bag tracker lost synchronization')
                planner=adaptive_settings(env,max_depth=args.search_depth,root_width=args.search_roots,
                    scenarios=args.search_scenarios,simulations=args.search_simulations,budget_ms=args.search_budget_ms,
                    adaptive=search_mode=='adaptive')
                planner['batch_size']=args.search_batch_size
            def report_search(info):
                search_info.update(info)
                trace('mcts_decision',step=step,**info)
                activity(f"MCTS depth {info['depth']} | rounds {info['completed_rounds']} | nodes {info['expanded']} | {info['elapsed_ms']:.0f} ms" if info['completed_rounds'] else f"MCTS budget expired; greedy fallback | {info['elapsed_ms']:.0f} ms")
            action,sequence,predicted=choose(env,model,device=device,audit=audit,allow_soft_drop=config['allow_soft_drop'],
                planner=planner,tracker=tracker,cache=cache,guard=keyboard.guard,search_report=report_search,seed=step*100+81000)
            draws=1+int(action[2] and observation.hold==-1)
            initial_predicted=predicted if audit is not None else None
            record=dict(step=step,current=PIECE_NAMES[observation.piece],hold=observation.hold,queue=observation.queue,
                origin=observation.origin,use_hold=bool(action[2]),sequence=sequence,mode='play' if args.play else 'inspect',
                pace_ceiling_pps=args.pps,reaction_ms=args.reaction_ms,timing_jitter=args.timing_jitter,
                timing_seed=args.timing_seed,sampled_reaction_ms=reaction_delay*1000.,minimum_lock_interval=placement_interval)
            if search_info:record['search']={k:search_info.get(k,0) for k in ('depth','completed_rounds','expanded','elapsed_ms','candidate_ms','inference_ms','simulation_ms','cache_hits','cache_ms','evaluated_candidates','pathless_candidates','root_duplicates','geometry_cache_hits','geometry_cache_misses','sample_hits','sample_misses','frontier_duplicates','graph_hits','graph_nodes','expansion_hits','expansion_misses','reroot_matches','reroot_nodes','reroot_inputs','reroot_q_hits','reroot_edges','reroot_visits','retained_nodes','retained_bytes')}
            trace('placement_plan', **record)
            print(json.dumps(record),flush=True)
            if not args.play:
                keyboard.guard()
                raw=diagnostic_screenshot(config,user,hwnd);Image.fromarray(raw).save(out/'screen.png')
                annotated=raw.copy();x,y,w,h=config['board']
                for row in range(21):cv2.line(annotated,(x,y+round(row*h/20)),(x+w,y+round(row*h/20)),(255,255,255),1)
                for col in range(11):cv2.line(annotated,(x+round(col*w/10),y),(x+round(col*w/10),y+h),(255,255,255),1)
                for box in [config['hold'],*config['queue']]:
                    bx,by,bw,bh=box;cv2.rectangle(annotated,(bx,by),(bx+bw,by+bh),(255,255,255),1)
                from external_clients.screenshot_privacy import mask_screenshot
                Image.fromarray(mask_screenshot(annotated,config)).save(out/'calibration-overlay.png')
                np.save(out/'detected_locked_board.npy',locked)
                if args.track_seconds:
                    record['observed_fall']=track_fall(config,env,keyboard,args.report,args.track_seconds)
                print('Suggested sequence only; inspect screen.png and detected.json. No keys sent.',flush=True)
                (out/'detected.json').write_text(json.dumps(record,indent=2));return
            fresh=movement_frame(config,env,0,0,keyboard)
            if fresh is None:
                last_seen,combo,b2b,_=wait_for_advance(config,env,None,keyboard)
                last_lock=time.monotonic()
                locked=last_seen.board;current=last_seen.piece;hold=last_seen.hold;expected_queue=last_seen.queue
                if tracker is not None:
                    try:tracker.advance(last_seen.queue,1)
                    except ValueError as error:raise DetectionError(str(error)) from error
                trace('automatic_lock_observed',step=step,garbage_rows_received=last_seen.garbage_rows_received,garbage_holes=list(last_seen.garbage_holes))
                print('Queue changed while planning; discarded old plan.',flush=True)
                continue
            if fresh.hold!=observation.hold:raise DetectionError('Hold changed while planning')
            if action[2]:
                # Observe the real post-hold spawn, then re-plan without another hold.
                next_piece=observation.hold if observation.hold!=-1 else observation.queue[0]
                next_queue=observation.queue if observation.hold!=-1 else observation.queue[1:]
                keyboard.tap('c')
                swapped=stable(config,locked,next_piece,keyboard)
                if swapped.hold!=observation.piece or swapped.queue[:len(next_queue)]!=next_queue:
                    raise DetectionError('Hold/preview did not change as expected')
                # Preserve the search-selected landing when it remains reachable after
                # the verified hold; otherwise let legal greedy correction take over.
                preferred=(action[0],action[1],False,action[3]) if search_mode!='greedy' else None
                observation=swapped;env=environment(observation,model,combo,b2b,time.monotonic()-started)
                env.placement_rate=args.pps
                env.hold_used=True;action,sequence,predicted=choose(env,model,device=device,allow_hold=False,audit=audit,audit_stage='post_hold',allow_soft_drop=config['allow_soft_drop'],preferred_action=preferred,guard=keyboard.guard)
                record.update(executed_after_hold=sequence,search_hold_landing_preserved=(action==preferred) if preferred is not None else None)
                trace('post_hold_plan', step=step, sequence=sequence)
            # Base the next deadline on the actual previous lock, never a global
            # schedule: slow inference must not be followed by catch-up bursts.
            drop_after=0. if last_lock is None else last_lock+placement_interval
            activity('Executing verified placement')
            predicted,queue_changed,replans,executed=execute_observed(
                config,env,sequence,predicted,model,keyboard,args.report,drop_after,record,audit=audit,device=device)
            record['gravity_replans']=replans;record['executed_keys']=executed
            activity('Verifying placement and queue advance')
            verified,combo,b2b,resynchronized=wait_for_advance(config,env,predicted,keyboard)
            now=time.monotonic()
            record['lock_interval_seconds']=None if last_lock is None else now-last_lock
            last_lock=now
            last_seen=verified
            locked=verified.board;current=verified.piece;hold=verified.hold;expected_queue=verified.queue
            record['resynchronized_to_actual_placement']=resynchronized
            record['stale_sequence_cancelled']=queue_changed
            record['verified']=True
            record['garbage_rows_received']=verified.garbage_rows_received
            record['garbage_holes']=list(verified.garbage_holes)
            trace('verified_placement', **record)
            if tracker is not None:
                try:tracker.advance(verified.queue,draws)
                except ValueError as error:raise DetectionError(str(error)) from error
            if audit is not None:
                from external_clients.decision_audit import compare_boards,compare_after_garbage,safe_emit
                safe_emit(audit,'placement_comparison',lambda:dict(
                    original=compare_boards(initial_predicted.board[2:],verified.board),
                    final=compare_boards(predicted.board[2:],verified.board),
                    original_after_garbage=compare_after_garbage(initial_predicted.board[2:],verified.board,verified.garbage_holes),
                    final_after_garbage=compare_after_garbage(predicted.board[2:],verified.board,verified.garbage_holes),
                    actual_combo=int(combo),actual_back_to_back=int(b2b),
                    original_combo=int(initial_predicted.combo),original_back_to_back=int(initial_predicted.back_to_back),
                    final_combo=int(predicted.combo),final_back_to_back=int(predicted.back_to_back),
                    observed_hold=int(verified.hold),observed_queue=list(verified.queue),
                    received_garbage_rows=verified.garbage_rows_received,
                    garbage_holes=list(verified.garbage_holes),
                    recovered=bool(resynchronized)))
            if args.report:args.report(verified)
            print(f"Lock {step+1} verified | fell {record['fall_rows']} rows | "
                  f"model replans {record['model_replans']} | recovered {resynchronized} | garbage +{verified.garbage_rows_received}",flush=True)
            with (out/'moves.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print('Placement cap reached; stopped.',flush=True)
    except (DetectionError,KeyboardInterrupt) as error:
        terminal=isinstance(error,RoundEnded)
        if terminal:
            trace('round_end',step=step,reason=str(error),last_lock_verified=False)
        activity(('Round ended: ' if terminal else 'Input stopped: ')+str(error))
        print('ROUND ENDED (possible overlay):' if terminal else 'PAUSED:',error,flush=True)
        (out/'stopped.txt').write_text(str(error))
        try:
            Image.fromarray(diagnostic_screenshot(config,user,hwnd)).save(out/'stopped.png')
        except Exception as capture_error:
            print('Diagnostic screenshot withheld:',capture_error,flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.set_defaults(stop=None,report=None)
    p.add_argument('--client',choices=CLIENTS,default='jstris')
    p.add_argument('--engine',choices=('fast','reference'),help='Shared native engine profile (default fast)')
    p.add_argument('--mcts-precision',choices=('fp32','fp16'),help='FP16 MCTS uses CUDA autocast; default FP32')
    p.add_argument('--search-mode',choices=('greedy','mcts','adaptive'),default='greedy')
    p.add_argument('--search-depth',type=int,choices=range(1,8),default=7)
    p.add_argument('--search-budget-ms',type=float,default=250.)
    p.add_argument('--search-roots',type=int,default=4)
    p.add_argument('--search-scenarios',type=int,default=2)
    p.add_argument('--search-simulations',type=int,default=4)
    p.add_argument('--search-batch-size',type=int,default=256)
    p.add_argument('--inference-device',choices=('cpu','cuda'),default='cpu',help='Opt-in inference device; benchmark agreement before selecting CUDA')
    p.add_argument('--inference-threads',type=int,default=2,choices=range(1,33),metavar='1..32')
    p.add_argument('--capture-backend',choices=('pillow','mss','mss-region'),default='pillow',help='Optional synchronous capture backend; calibration remains Pillow')
    p.add_argument('--debug-events-only',action='store_true',help='When GUI Debug mode is enabled, record events/timings without video')
    p.add_argument('--pause-passive-preview',action='store_true',help='Suspend independent raw preview during armed/inspect sessions; keep verified board display')
    p.add_argument('--allow-soft-drop',action='store_true',help='Opt-in feedback-controlled soft drops and tucks in permitted Jstris local practice')
    p.add_argument('--soft-drop-key',help='Override calibrated soft-drop key (default DOWN; use the actual binding)')
    p.add_argument('--practice-garbage',action='store_true',help='Accept verified visible garbage after locks in permitted local Jstris built-in-bot practice only; not for public rooms')
    p.add_argument('--track-seconds',type=int,choices=range(0,11),default=0,
                   help='Observe the first fall during inspection (GUI defaults to 3 seconds)')
    p.add_argument('--config',type=Path,help='Default client_data/<client>-calibration.json')
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--gui',action='store_true',help='Open the Windows solo control panel')
    modes.add_argument('--calibrate',action='store_true');modes.add_argument('--inspect',action='store_true');modes.add_argument('--play',action='store_true')
    p.add_argument('--model',type=Path,default=Path('logs/combined-pruning-pilot-20261208/training/prune25/model_step5000.pth'))
    p.add_argument('--max-pieces',type=int,default=50);p.add_argument('--output',type=Path)
    p.add_argument('--pps',type=float,default=1.,help='Maximum placement pace; default1. Actual play may be slower; no catch-up bursts')
    p.add_argument('--reaction-ms',type=float,default=150.,help='Delay after observing each piece before planning; default150ms')
    p.add_argument('--timing-jitter',type=float,default=.2,help='Bounded uniform variation: reaction +/-fraction, placement interval +0..fraction; default0.2')
    p.add_argument('--timing-seed',type=int,help='Optional reproducible timing seed; does not change model/game random streams')
    return p


def dispatch(args):
    from tetris_ai import native_search
    if getattr(args,'engine',None) is not None:native_search.set_engine(args.engine)
    native_search.configure_v12(precision=getattr(args,'mcts_precision',None))
    if getattr(args,'engine',None)=='fast':native_search.set_backend('native')
    print('ENGINE',native_search.engine_config(),flush=True)
    if args.config is None:
        from external_clients.client_paths import calibration_path
        args.config=calibration_path(args.client)
    if args.gui:
        from external_clients.visual_gui import launch
        return launch(args,dispatch)
    if args.calibrate:calibrate(args)
    else:
        from external_clients.capture_backend import capture_scope
        backend=getattr(args,'capture_backend','pillow')
        with timing_session(getattr(args,'debug_event',None)):
            if backend=='pillow':
                run(args)
            else:
                windows()  # preserve primary-screen DPI convention before capture initialization
                config=json.loads(args.config.read_text(encoding='utf-8'))
                with capture_scope(backend,config):
                    run(args)


if __name__=='__main__':
    dispatch(parser().parse_args())
