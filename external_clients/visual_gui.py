"""Windows solo panel with automatic, independent, read-only board preview."""
import copy
import json
from contextlib import redirect_stdout
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from tetris_ai.tetris import TETROMINOS
from .visual_client import PIECE_NAMES
from .jstris_visual import CLIENTS, windows
from .live_preview import capture_preview
from .client_paths import calibration_path

COLORS = ['#41d9ec', '#bc83ff', '#ffac55', '#629afa', '#ff6972', '#66d491', '#f8d460']


class Output:
    def __init__(self, events, debug=None):
        self.events = events
        self.debug = debug

    def write(self, text):
        self.events.put(('text', text))
        if self.debug is not None and text.strip():
            self.debug.event('console', text=text)
        return len(text)

    def flush(self):
        pass


class Panel:
    def __init__(self, root, defaults, dispatch):
        self.root, self.defaults, self.dispatch = root, defaults, dispatch
        self.events = SimpleQueue()
        self.stop = Event()
        self.busy = self.closing = False
        self.preview_inflight = False
        self.mode = None
        self.last_activity = 'Idle'
        self.preview_generation = 0
        self.fields = {}
        self.controls = []
        self.prepared_model = None
        self.session_buttons = []
        root.title('Solo practice / Live visual pilot')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        body = ttk.Frame(root, padding=20)
        body.grid(sticky='nsew')
        body.columnconfigure(1, weight=1)
        body.rowconfigure(11, weight=1)
        ttk.Label(body, text='Solo practice', font=('Segoe UI', 18, 'bold')).grid(row=0, column=0, columnspan=2, sticky='w')
        self.status = tk.StringVar(value='Disarmed')
        ttk.Label(body, textvariable=self.status, foreground='#12665d', font=('Segoe UI', 11, 'bold')).grid(row=0, column=2, sticky='e')
        self.client = ttk.Combobox(body, values=list(CLIENTS.values()), state='readonly', width=14)
        self.client.set(CLIENTS[defaults.client])
        self.client.grid(row=1, column=0, sticky='w', pady=10)
        self.client.bind('<<ComboboxSelected>>', self.change_client)
        self.profile = tk.StringVar()
        ttk.Label(body, textvariable=self.profile).grid(row=1, column=1, columnspan=2, sticky='w')
        self.change_client()
        for i, (key, label) in enumerate([('model', 'Model weights'), ('pps', 'Max pieces / s'),
                                          ('reaction_ms', 'Reaction (ms)'), ('max_pieces', 'Piece limit')], 2):
            ttk.Label(body, text=label).grid(row=i, column=0, sticky='w', pady=4)
            value = tk.StringVar(value=str(getattr(defaults, key)))
            self.fields[key] = value
            entry = ttk.Entry(body, textvariable=value, width=40 if key == 'model' else 12)
            entry.grid(row=i, column=1, sticky='ew' if key == 'model' else 'w', pady=4)
            self.controls.append(entry)
            if key == 'model':
                entry.xview_moveto(1)
        browse = ttk.Button(body, text='Browse...', command=self.browse)
        browse.grid(row=2, column=2, padx=(8, 0))
        self.controls.append(browse)
        self.model_status = tk.StringVar(value='Model not loaded')
        load_row = ttk.Frame(body)
        load_row.grid(row=6, column=0, columnspan=3, sticky='ew', pady=4)
        self.load_button = ttk.Button(load_row, text='Load model', command=self.load_model)
        self.load_button.pack(side='left', padx=(0,8))
        self.controls.append(self.load_button)
        ttk.Label(load_row, textvariable=self.model_status).pack(side='left')
        self.fields['model'].trace_add('write', self.model_changed)
        ttk.Label(body, text='Preview reads calibrated screen regions even without game focus.\n'
                  'For playback: load model first, then arm a fresh empty solo game.\n'
                  'Arm once, then focus the calibrated solo game. F9 or Esc stops input.').grid(
                      row=7, column=0, columnspan=3, sticky='w', pady=12)
        actions = ttk.Frame(body)
        actions.grid(row=8, column=0, columnspan=3, sticky='ew')
        for mode, label in [('calibrate', 'Calibrate'), ('inspect', 'Detailed inspect'), ('play', 'Arm playback')]:
            button = ttk.Button(actions, text=label, command=lambda m=mode: self.start(m))
            button.pack(side='left', padx=(0, 8))
            self.controls.append(button)
            if mode != 'calibrate':
                self.session_buttons.append(button)
        self.cancel = ttk.Button(actions, text='Stop', command=self.stop.set, state='disabled')
        self.cancel.pack(side='right')
        self.debug_mode = tk.BooleanVar(value=False)
        debug = ttk.Checkbutton(actions, text='Debug mode', variable=self.debug_mode)
        debug.pack(side='left', padx=(0, 8))
        self.controls.append(debug)
        self.practice_garbage = tk.BooleanVar(value=getattr(defaults,'practice_garbage',False))
        garbage = ttk.Checkbutton(actions,text='Practice garbage',variable=self.practice_garbage)
        garbage.pack(side='left',padx=(0,8))
        self.controls.append(garbage)
        search=ttk.LabelFrame(body,text='Engine search',padding=6)
        search.grid(row=9,column=0,columnspan=3,sticky='ew',pady=6)
        self.search_mode=tk.StringVar(value=getattr(defaults,'search_mode','greedy'))
        mode=ttk.Combobox(search,textvariable=self.search_mode,values=('greedy','adaptive','mcts'),width=12,state='readonly')
        mode.grid(row=0,column=0,sticky='w');self.search_combo=mode
        self.controls.append(mode)
        for i,(key,label,default) in enumerate([('search_depth','Depth',7),('search_budget_ms','Budget ms',250),
                ('search_roots','Roots',4),('search_scenarios','Scenarios',2),('search_simulations','Rollouts',4)],1):
            ttk.Label(search,text=label).grid(row=0,column=i,sticky='w',padx=3)
            self.fields[key]=tk.StringVar(value=str(getattr(defaults,key,default)))
            entry=ttk.Entry(search,textvariable=self.fields[key],width=7)
            entry.grid(row=1,column=i,sticky='w',padx=3);self.controls.append(entry)
        ttk.Label(search,text='Adaptive: reduces depth/breadth to fit time. Greedy fallback if no round finishes.').grid(row=2,column=0,columnspan=6,sticky='w')
        ttk.Label(body, text='Session log', font=('Segoe UI', 10, 'bold')).grid(row=10, column=0, sticky='w', pady=(8, 4))
        self.log = tk.Text(body, width=62, height=10, wrap='word', state='disabled',
                           bg='#142135', fg='#dce8f5', relief='flat', padx=10, pady=8)
        self.log.grid(row=11, column=0, columnspan=3, sticky='nsew')
        side = ttk.Frame(body, padding=(22, 0, 0, 0))
        side.grid(row=0, column=3, rowspan=12, sticky='n')
        ttk.Label(side, text='Detected board', font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(4, 10))
        self.canvas = tk.Canvas(side, width=180, height=360, bg='#101a2b', highlightthickness=0)
        self.canvas.pack()
        self.info = tk.StringVar()
        ttk.Label(side, textvariable=self.info, font=('Consolas', 10), wraplength=255).pack(anchor='w', pady=10)
        self.activity = tk.StringVar(value='Idle / input disarmed')
        ttk.Label(side, text='Session activity', font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        ttk.Label(side, textvariable=self.activity, wraplength=255).pack(anchor='w', pady=(4, 10))
        self.draw(None)
        self.refresh_model_controls()
        root.after(50, self.poll)
        root.after(100, self.preview_tick)

    def change_client(self, event=None):
        self.key = list(CLIENTS)[self.client.current()]
        self.path = self.defaults.config if self.key == self.defaults.client else calibration_path(self.key)
        self.profile.set(f'{self.path.name}   /   ' + ('Saved' if self.path.is_file() else 'Needs calibration'))
        if event:
            self.preview_generation += 1
            self.draw(None)

    def browse(self):
        path = filedialog.askopenfilename(filetypes=[('Model weights', '*.pth'), ('All files', '*')])
        if path:
            self.fields['model'].set(path)
            self.controls[0].xview_moveto(1)

    def draw(self, seen):
        """Verified gameplay state, used only by the existing strict adapter."""
        self.canvas.delete('all')
        self.info.set('Awaiting observation')
        active = set()
        if seen is not None:
            x, y = seen.origin
            active = {(x + dx, y + dy - 2) for dx, dy in TETROMINOS[seen.piece][seen.rotation]}
            hold = '-' if seen.hold == -1 else PIECE_NAMES[seen.hold]
            queue = ' '.join(PIECE_NAMES[i] for i in seen.queue)
            self.info.set(f'Verified piece {PIECE_NAMES[seen.piece]}   Hold {hold}\nNext {queue}\nX {x}  Y {y}  Rot {seen.rotation}')
        for r in range(20):
            for c in range(10):
                fill = '#1e3047'
                if (c, r) in active:
                    fill = COLORS[seen.piece]
                elif seen is not None and seen.board[r, c]:
                    fill = '#92a5bd'
                self.canvas.create_rectangle(c*18+1, r*18+1, c*18+17, r*18+17, fill=fill, outline='')

    def draw_preview(self, frame):
        """Render observations even when active piece/locked history is ambiguous."""
        self.canvas.delete('all')
        for r in range(20):
            for c in range(10):
                label = int(frame.cells[r, c])
                if 0 <= label < 7:
                    fill = COLORS[label]
                elif 7 <= label < 14:
                    color = COLORS[label-7]
                    fill = '#' + ''.join(f'{int(color[i:i+2],16)//2:02x}' for i in (1,3,5))
                elif label == 14:
                    fill = '#999999'
                else:
                    fill = '#1e3047' if label == -1 else '#a38b61'
                self.canvas.create_rectangle(c*18+1, r*18+1, c*18+17, r*18+17, fill=fill, outline='')
        def name(i):
            return '?' if i is None else ('-' if i == -1 else PIECE_NAMES[i])
        unknown = frame.unknown_count
        note = f'{unknown} uncertain cells; retrying' if unknown else 'Raw cells readable'
        ghost_count = int(((frame.cells >= 7) & (frame.cells < 14)).sum())
        note += f'\nGhost cells: {ghost_count} | Gray cells: {frame.garbage_count}'
        if unknown:
            r, c = next((r, c) for r in range(20) for c in range(10) if frame.cells[r, c] == -2)
            note += f' (first: row {r+1}, col {c+1})'
            if frame.first_unknown_rgb is not None:
                note += f'\nMedian RGB {frame.first_unknown_rgb}'
        if frame.meter_fraction is not None:
            note += f'\nMeter changed: {frame.meter_fraction:.0%} of height (unverified)'
        else:
            note += '\nMeter: not calibrated / unavailable'
        if frame.opponent_cells is not None:
            note += '\nOpponent preview: '+str(int((frame.opponent_cells==-2).sum()))+' uncertain cells'
        if frame.hold is None or any(i is None for i in frame.queue):
            note += '\nHold/preview uncertain; retrying'
        self.info.set(f'Raw desktop preview (unverified)\nHold {name(frame.hold)}  Next {" ".join(name(i) for i in frame.queue)}\n{note}\n{frame.status}\nActive pose not assumed')

    def preview_tick(self):
        """At most one short capture worker. Never share Tk objects with it."""
        if self.closing:
            return
        paused=getattr(self.defaults,'pause_passive_preview',False) and self.mode in ('play','inspect')
        if not paused and self.mode != 'calibrate' and not self.preview_inflight:
            if self.path.is_file():
                self.preview_inflight = True
                generation, client, path = self.preview_generation, self.key, self.path
                Thread(target=self.preview_worker, args=(generation, client, path), daemon=True).start()
            else:
                if not self.busy:
                    self.status.set('Needs calibration')
                self.info.set('Calibrate to enable automatic preview')
        self.root.after(150, self.preview_tick)

    def preview_worker(self, generation, client, path):
        try:
            config = json.loads(path.read_text(encoding='utf-8'))
            result = capture_preview(config, client)
            self.events.put(('preview', (generation, result, None)))
        except Exception as error:
            # A bad frame must not end observation. No keyboard calls occur here.
            self.events.put(('preview', (generation, None, str(error))))

    def model_changed(self, *_):
        self.prepared_model = None
        self.refresh_model_controls()

    def refresh_model_controls(self):
        ready = self.prepared_model is not None and self.prepared_model.matches(self.fields['model'].get())
        if self.mode == 'load':
            self.model_status.set('Loading model (disarmed)')
        elif ready:
            self.model_status.set(f"Model ready on {self.prepared_model.device.upper()} ({self.prepared_model.timings['total_seconds']:.2f}s)")
        else:
            self.model_status.set('Model not loaded / reload required')
        for button in self.session_buttons:
            button.configure(state='normal' if ready and not self.busy else 'disabled')

    def load_model(self):
        if self.busy:
            return
        path = Path(self.fields['model'].get())
        if not path.is_file():
            messagebox.showerror('Check settings', 'Select an existing model file.')
            return
        self.prepared_model = None
        self.mode = 'load'
        self.set_busy(True)
        self.status.set('Loading / Disarmed')
        self.activity.set('Loading model; do not start the game yet')
        Thread(target=self.load_worker, args=(path,)).start()

    def load_worker(self, path):
        try:
            from .model_readiness import prepare_model
            prepared = prepare_model(path, lambda msg:self.events.put(('activity',msg)),device=getattr(self.defaults,'inference_device','cpu'),threads=getattr(self.defaults,'inference_threads',2))
            self.events.put(('model_loaded', (prepared, None)))
        except Exception as error:
            self.events.put(('model_loaded', (None, str(error))))

    def set_busy(self, busy):
        self.busy = busy
        self.client.configure(state='disabled' if busy else 'readonly')
        for widget in self.controls:
            widget.configure(state='disabled' if busy else 'normal')
        self.search_combo.configure(state='disabled' if busy else 'readonly')
        self.cancel.configure(state='normal' if busy and self.mode != 'load' else 'disabled')
        self.refresh_model_controls()

    def start(self, mode):
        if self.busy:
            return
        args = copy.copy(self.defaults)
        args.client, args.config, args.gui = self.key, self.path, False
        args.practice_garbage = self.key=='jstris' and self.practice_garbage.get()
        # Explicit reset avoids inheriting an unrelated mode from CLI defaults.
        for name in ('inspect', 'play', 'calibrate'):
            setattr(args, name, name == mode)
        if mode == 'inspect':
            args.track_seconds = args.track_seconds or 3
        if mode != 'calibrate':
            try:
                args.model = Path(self.fields['model'].get())
                if not args.config.is_file():
                    raise ValueError('Calibrate this game first.')
                if not args.model.is_file():
                    raise ValueError('Select an existing model file.')
                if self.prepared_model is None or not self.prepared_model.matches(args.model):
                    self.refresh_model_controls()
                    raise ValueError('Load the selected model while disarmed first.')
                args.prepared_model = self.prepared_model
                args.require_prepared_model = True
                for key, kind in [('pps', float), ('reaction_ms', float), ('max_pieces', int)]:
                    setattr(args, key, kind(self.fields[key].get()))
                args.search_mode=self.search_mode.get()
                for key in ('search_depth','search_budget_ms','search_roots','search_scenarios','search_simulations'):
                    setattr(args,key,(float if key=='search_budget_ms' else int)(self.fields[key].get()))
                if args.search_mode!='greedy':
                    import math
                    if self.key!='jstris':raise ValueError('Search is currently Jstris solo only')
                    if not 1<=args.search_depth<=7 or not math.isfinite(args.search_budget_ms) or args.search_budget_ms<=0 or min(args.search_roots,args.search_scenarios,args.search_simulations)<1:
                        raise ValueError('Depth 1–7 and positive search budget/counts required.')
            except ValueError as error:
                messagebox.showerror('Check settings', str(error))
                return
        if mode == 'play' and not messagebox.askokcancel('Arm solo playback',
                f'Allow keyboard input for up to {args.max_pieces} pieces in {self.client.get()}?\n'+
                ('Use only permitted local built-in-bot practice; never public rooms. ' if args.practice_garbage else 'Use only permitted solo practice. ')+
                'Verify calibration first. F9 stops playback.',
                default='cancel'):
            return
        self.preview_generation += 1  # discard any in-flight preview when mode changes
        self.mode = mode
        self.activity.set({'play': 'Armed; waiting for calibrated solo game', 'inspect': 'Inspecting; waiting for calibrated game', 'calibrate': 'Calibrating'}[mode])
        self.stop.clear()
        args.stop = self.stop
        args.report = lambda seen: self.events.put(('board', seen))
        args.debug_mode = mode == 'play' and self.debug_mode.get()
        args.start_on_focus = True  # GUI confirmation is the one-time authorization
        args.activity = lambda message: self.events.put(('activity', message))
        self.set_busy(True)
        self.status.set(dict(play='Armed', inspect='Read only', calibrate='Calibrating')[mode])
        self.info.set('Waiting for calibrated game focus' if mode != 'calibrate' else 'Calibration in progress')
        Thread(target=self.worker, args=(args,)).start()

    def worker(self, args):
        debug = None
        outcome = 'Dispatch returned; see event timeline'
        try:
            if getattr(args, 'debug_mode', False):
                try:
                    from .debug_session import DebugSession
                    config = json.loads(args.config.read_text(encoding='utf-8'))
                    debug = DebugSession(config, args.client, settings={
                        'model': args.model.name, 'pps': args.pps,
                        'reaction_ms': args.reaction_ms, 'max_pieces': args.max_pieces,
                        'practice_garbage': args.practice_garbage,
                        'search_mode':args.search_mode,'search_depth':args.search_depth,'search_budget_ms':args.search_budget_ms,
                        'allow_soft_drop': getattr(args,'allow_soft_drop',False),
                        'model_preparation_seconds': args.prepared_model.timings,
                    }, record_video=not getattr(args,'debug_events_only',False),capture_backend=getattr(args,'capture_backend','pillow'))
                    report, activity = args.report, args.activity
                    def report_debug(seen):
                        debug.observation(seen)
                        report(seen)
                    def activity_debug(message):
                        debug.event('activity', message=message)
                        activity(message)
                    args.report = report_debug
                    args.activity = activity_debug
                    args.debug_event = debug.event
                    debug.start()
                    self.events.put(('text', '\nDebug mode: '+('events and timings only; no video.' if getattr(args,'debug_events_only',False) else 'recording masked session locally.')+'\n'))
                except Exception as error:
                    self.events.put(('text', f'\nDebug recording setup failed: {error}\n'))
            with redirect_stdout(Output(self.events, debug)):
                self.dispatch(args)
        except Exception as error:
            outcome = 'Exception: ' + str(error)
            if debug is not None:
                debug.event('exception', message=str(error))
            self.events.put(('text', f'\nStopped: {error}\n'))
        finally:
            if debug is not None:
                try:
                    self.events.put(('text', '\nFinalizing debug ZIP...\n'))
                    archive = debug.finish(outcome)
                    self.events.put(('text', f'\nDebug archive: {archive}\nReview before sharing.\n'))
                except Exception as error:
                    self.events.put(('text', f'\nDebug archive failed: {error}\nPartial files: {debug.folder}\n'))
            self.events.put(('done', None))

    def poll(self):
        while not self.events.empty():
            kind, data = self.events.get()
            if kind == 'model_loaded':
                prepared, error = data
                self.prepared_model = prepared
                self.mode = None
                self.set_busy(False)
                self.status.set('Disarmed')
                self.activity.set('Model ready; arm before starting a fresh solo game' if prepared else 'Model load failed')
                if self.closing:
                    self.root.destroy()
                    return
                if error:
                    messagebox.showerror('Model load failed', error)
                elif prepared:
                    self.events.put(('text', 'Model preparation (seconds): '+json.dumps(prepared.timings)+'\n'))
            elif kind == 'done':
                self.mode = None
                self.set_busy(False)
                self.status.set('Disarmed')
                self.activity.set('Disarmed / last activity: ' + self.last_activity)
                self.change_client()
                if self.closing:
                    self.root.destroy()
                    return
            elif kind == 'preview':
                self.preview_inflight = False
                generation, frame, error = data
                if generation != self.preview_generation or self.mode == 'calibrate' or self.closing or (getattr(self.defaults,'pause_passive_preview',False) and self.mode in ('play','inspect')):
                    continue
                if error is not None:
                    if not self.busy:
                        self.status.set('Preview waiting')
                    self.info.set(f'{error}\nRetrying automatically\nBoard shows last valid frame')
                else:
                    if not self.busy:
                        self.status.set('Live / Disarmed')
                    self.draw_preview(frame)
            elif kind == 'activity':
                self.last_activity = data
                self.activity.set(data)
            elif kind == 'board':
                self.draw(data)
            else:
                line = data.strip()
                if line.startswith(('PAUSED:', 'Stopped:', 'Waiting for queue change', 'Lock ', 'Queue changed', 'Placement cap reached')):
                    self.last_activity = line[:220]
                    self.activity.set(self.last_activity)
                self.log.configure(state='normal')
                self.log.insert('end', data)
                self.log.see('end')
                self.log.configure(state='disabled')
        self.root.after(50, self.poll)

    def close(self):
        self.closing = True
        self.preview_generation += 1
        if self.busy:
            self.stop.set()
        else:
            self.root.destroy()


def launch(defaults, dispatch):
    windows()
    root = tk.Tk()
    Panel(root, defaults, dispatch)
    root.mainloop()
