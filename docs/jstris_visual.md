# Jstris and TETR.IO solo panel (Windows)

This adapter reads screen pixels and optionally sends keyboard taps. It does not access the game's JavaScript, network API, hidden rows or opponent board. Both game profiles require live verification.

## Control panel

```powershell
python -m external_clients.jstris_visual --gui
```

Choose Jstris or TETR.IO and a trusted model. Calibrate each game separately. The panel uses `client_data/jstris-calibration.json` or `client_data/tetrio-calibration.json`. Legacy calibration files belong to Jstris. The passive preview reads the calibrated regions even while another window has focus. It is not a verified game state, and an obscured or moved game may produce unrelated pixels. For keyboard playback the foreground title must start with the selected game name, and the game must stay unobstructed and focused.

Choose **Detailed inspect**, then focus a fresh solo game. The GUI waits up to 30 seconds for the calibrated foreground and up to 12 seconds for a stable initial observation. No F8 is needed in the GUI. For up to three seconds the panel follows the current piece without sending keys. Check the hold, queue and colored piece against the game. Gray cells show the verified stack. The measured rows per second include time spent resting on the stack and can vary with the capture interval. A queue change ends the sample. The command-line equivalent for TETR.IO is `python -m external_clients.jstris_visual --client tetrio --inspect --track-seconds 3`. Add `--client tetrio` to the other examples for that profile.

For a permitted solo test, set a small piece limit, choose **Arm playback**, confirm and focus a new empty game. The GUI does not require F8; the CLI still does. Stop with F9, Escape or **Stop**. Each run needs fresh arming. Initial unreadable frames are retried with the reason shown in the activity panel. Focus loss or unrecoverable mismatch during input ends that run; the independent passive preview continues. The panel uses the same key bindings and restrictions as the CLI. Public matches are unsupported.

The adapter positions the piece early and watches for falls and automatic locks while waiting for the drop deadline. On a vertical change it simulates the remaining inputs from the measured row. It keeps them only when the legal replay matches the expected board, combo and back-to-back state. Otherwise it asks the model for a new route. The adapter holds input on uncertain frames and retries up to four times during movement. Repeated uncertainty stops playback. The session log records measured fall rows during execution and how often the model replanned.

Use a fresh, empty **solo practice** game at low/starting gravity, standard solid guideline colors, ghost disabled and exactly five visible previews. Zero gravity is no longer required. No incoming garbage. Keep the browser on the primary monitor at a fixed size/zoom. A private/solo mode does not itself establish permission for automation; use a permitted testing setup. This adapter has no account or leaderboard management.

## Calibrate

```powershell
python -m external_clients.jstris_visual --calibrate
```

Within five seconds focus the Jstris browser tab. The tool captures a still screenshot and opens selection windows. Drag rectangles for:

1. Board interior: exactly **10 columns by 20 visible rows**, excluding its border and hidden rows.
2. Hold piece area, excluding text.
3. Each of the five preview slots, from next piece downward, excluding labels.

Press Enter after each selection; Escape cancels. Calibration is saved to `client_data/jstris-calibration.json`. Running calibration again replaces that file only after all seven selections are accepted; cancelling preserves the previous calibration. To keep separate profiles, use `--config client_data/jstris-calibration-2.json`, passing the same path to subsequent commands.

A faint grid appears **inside the rectangle you are dragging**, and resizes with it:10columns by20rows for the board,4columns by2rows for each hold/preview selection. There is no full-screen grid. Accepted boxes remain outlined and labeled. The preview grid is an alignment aid, not a required cell layout: enclose the piece with a little margin and exclude text. Drag again to redraw; C clears; Enter/Space accepts; Escape cancels. Guides never enter the detector's screenshots.

## Inspect without sending keys

```powershell
python -m external_clients.jstris_visual --inspect
```

Focus the fresh Jstris game and press **F8**. This reports the detected current piece, hold, five previews, spawn origin and suggested movement. Screenshots, grid overlay and detected JSON appear in a new `client_data/jstris-visual-*` directory. Check the overlay matches every cell and that reported pieces match the screen before enabling play. IDs are `0=I,1=T,2=L,3=J,4=Z,5=S,6=O`; `-1` means empty hold.

If the first active piece is entirely hidden, identification is impossible from pixels alone. Bring it down until visible without rotating/moving sideways, then inspect again. Later hidden spawns can use the previously observed next piece; unseen randomizer contents are never used for decisions. The tool requires a fresh empty board; it cannot attach partway through a game because combo/B2B history and locked cells would be unknown.

## Bounded keyboard test

Match the game's bindings to **Left/Right arrows, Up = clockwise, Z = counterclockwise, C = hold, Space = hard drop**. Bindings and tap/gap durations are editable in the calibration JSON. Key repeat must not produce repeated moves during a45ms tap. Never hold other keys during playback.

```powershell
python -m external_clients.jstris_visual --play --max-pieces 5
```

Focus Jstris and press **F8** to start. **F9 or Escape** stops playback; changing window focus/tab title, moving/resizing the window, a detection error or a board/queue mismatch also stops it. Each key is released even on interruption. The adapter never clicks or changes window focus. The first test is deliberately five placements. Once verified, use `--max-pieces 50` on a fresh empty game.

Default model: `logs/combined-pruning-pilot-20261208/training/prune25/model_step5000.pth`. Override with `--model <weights>` if desired. The adapter uses CPU inference and existing Pillow/OpenCV dependencies; no new packages are needed.

Playback defaults to a **1 deliberate piece/second ceiling**, a150ms observation delay, and individual45ms key taps separated by60ms gaps. It may be slower because of inference, movement and verification. Deadlines use the observed previous lock, so delays never cause catch-up bursts. `--pps 0.7 --reaction-ms 250` slows it further. Gravity can force a lock sooner than the deliberate-drop ceiling. Lock intervals are recorded in `moves.jsonl`. These are execution constraints, not a claim of human-equivalent reactions or attention.

## Current limits

Timing variation defaults to `--timing-jitter 0.2`: each observation delay is sampled uniformly from120-180ms and each minimum lock interval from1.0-1.2seconds at the default1PPS ceiling. Movement/inference/verification can make actual intervals longer. Key taps/gaps remain fixed for reliable input. Set jitter0 for deterministic delays, or use `--timing-seed 42` for repeatable timing samples. This RNG is separate from model/game random streams; sampled delays are logged. Variation is a pacing feature, not proof of human-equivalent play or permission to automate a client.

- Gravity feedback: reconstruct the piece's current position and tracked orientation before each movement tap. If it falls or an input was missed, replan from the observed pose. A queue advance triggers a fresh board read even if the requested placement failed or gravity forced the lock. Remaining stale keystrokes are cancelled, and the observed board is matched against legal placements to recover combo/B2B consistently. Stable checks allow vertical falling motion. If no queue advance occurs after the drop command, the adapter waits without repeating commands. Unreadable boards, ambiguous spin history, multi-piece skips or a game reset still pause input. This is not automatic game restarting.
- Gravity rate, lock delay/reset rules and execution deadlines are not yet part of CNN training or a timed movement simulator. High gravity may outpace capture/inference; bounded replanning stops instead of spinning forever. Low-gravity behavior needs real-client validation. Camera/keyboard feedback is not evidence that the CNN has learned human motor timing.
- Rotations/horizontal movement/hold/hard drop are supported. Candidates containing soft-drop movement are excluded, so this is a restricted policy, not an exact reproduction of evaluation gameplay. After hold, the new spawn is observed and the placement is replanned without another hold.
- The model uses the existing balanced rules as a **proxy**, not a verified exact Jstris attack table. Combo/B2B are tracked from verified placements with simulator semantics. No incoming garbage or multiplayer timing is supported in this first version.
- Missing legacy opponent summaries explicitly use height0, pending0 and rate1. This is not opponent-blind retraining. Board input stays20visible rows; predicted hidden occupancy triggers a stop.
- The measured Jstris palette requires the recorded solid skin and black background; the seven half-brightness ghost colors are recognized separately. Garbage, textured skins, overlays and uncertain colors still stop strict detection. Other client profiles retain their legacy classifier. Screen-size/window-position checks do not detect browser zoom; recalibrate after any layout change.
- Diagnostic screenshots under `client_data/` preserve only the seven calibrated rectangles and replace all other pixels with solid RGB (128,128,128) before saving. A changed focus, window geometry or screen size withholds the image. Nothing is uploaded.

If it pauses on an unrecoverable observation, inspect `stopped.txt` and `stopped.png`. A different but recognizable legal placement is recovered automatically; restarting the script still requires a fresh empty game.

## Architecture references

The passive observer and strict simulator adapter remain separate. The [TetrisAI computer vision project](https://github.com/Sheshkon/TetrisAI) also separates image recognition from game logic; [Tetris-RL](https://github.com/Astru5/Tetris-RL) documents a color-distance screen classifier. [Tetris Bot Protocol](https://github.com/tetris-bot-protocol/tbp-spec) illustrates a structured frontend/engine boundary. These references inform the architecture, not authorization to automate a third-party service; no third-party code was imported. Jstris documents its supported built-in bots in its [changelog](https://jstris.jezevec10.com/about/versions), not a public custom-bot import interface.

## Offline diagnostic recorder

Run `python -m external_clients.record_preview --seconds 20 --fps 20` from the repository root, then focus the calibrated game during the five-second countdown and play manually. Keep playback disarmed. The requested FPS is a ceiling; actual frame timestamps are recorded. Wrong focus, window geometry or screen size skips a frame. The recorder never sends keys and does not load a model.

The output directory is `client_data/jstris-recordings/<timestamp>/`, with a sibling ZIP containing lossless cropped PNGs and `manifest.json`. The manifest stores elapsed frame timestamps and packed-image rectangle coordinates, not absolute desktop coordinates or window titles. Only the calibrated board, hold and five preview rectangles are saved, without color conversion or resizing. Incorrect or obscured regions can still contain unrelated visible pixels: inspect the archive locally before sharing. The recorder does not upload anything. Do not commit recordings to a public repository. New stopped.png, screen.png and calibration-overlay.png diagnostics are redacted before saving. Older files are not modified.

Run `python -m unittest discover -s tests -p "test_record_preview.py" -v` to verify cropping and the mocked archive workflow.

### Jstris palette regression

The Jstris profile now uses a shared measured RGB palette in its passive preview and strict solo observation, with separate solid and half-brightness ghost classes. Ghosts render dimly in the preview and do not count as occupied cells in strict solo observation. Unknown cells are not silently treated as empty. End screens and countdown overlays are reported conservatively as uncertain/overlay frames, not as proof of an active game or of a particular mode. Other profiles are unchanged. The recorded skin is the only measured skin; the thresholds are not a universal palette calibration system.

Run `python -m unittest discover -s tests -p "test_jstris_palette.py" -v` and `python -m external_clients.replay_preview <local-recording.zip>` to check the pure classifier and replay a cropped recording without sending keys. The December 18 sample contained 301 captured frames: 137 non-gameplay overlay frames and 164 readable gameplay frames, all with separately recognized ghost cells. These are development-sample results, not an independent accuracy estimate or a validation of piece pose, lock history, multiplayer or real-time input. Recordings remain local and must not be committed. Existing solo-only authorization, input guards and bounded session behavior are unchanged.

### Screenshot privacy

The diagnostic capture takes a single desktop frame in memory and constructs a new image of the same dimensions with a solid gray background. Only the board, hold and five preview rectangles are copied. The overlay is masked again after drawing. The calibration selector and live recognition still use desktop pixels in memory; no raw desktop frame is saved by these diagnostic paths. The recorder continues to save only packed crops. If focus or geometry changes, or the calibration is invalid, the diagnostic image is withheld instead of falling back to an unmasked capture. The text error log is retained. Incorrect calibration or a notification covering a selected rectangle can still expose unrelated pixels within that rectangle, so review files before sharing. Previously saved screenshots are not automatically sanitized.

Run `python -m unittest discover -s tests -p "test_screenshot_privacy.py" -v` for redaction and mocked focus checks.

### GUI Debug mode (opt-in)

Before arming a permitted solo session, check **Debug mode**. Recording starts after the arm confirmation, before dispatch/model loading, and finalizes when the session ends (Stop, F9/Escape, focus loss, failure or piece cap). Uncheck the option for ordinary sessions. The debug worker does not send keys or alter input guards, pacing, gameplay or model selection.

The session creates `client_data/<client>-visual-debug-<timestamp>/` and a sibling ZIP. The archive contains `manifest.json`, `events.json` (JSON array), `events.jsonl` (incremental journal), and `video.avi` (FFV1 at nominal 10 FPS), or numbered masked PNG frames if FFV1 is unavailable. A frame's actual capture timestamp and status appear in the event timeline. A fully gray frame indicates withheld capture, such as before focus or on focus/geometry mismatch. Video capture stops at a best-effort 512 MiB file size limit; event logging continues until session end. All unselected pixels are solid gray; even injected capture sources are masked before recording. No audio or human keyboard recording is performed.

The timeline records arm settings, activity, console output, verified observations, planned moves, post-hold plans, attempted and Windows-dispatched input events, verified placement metrics, exceptions, frame timestamps and the end event. A successful Windows dispatch is not confirmation the game accepted the action. Console text can contain local paths, and selected regions can contain unexpected visible pixels, so review before sharing. Debug archives are local, ignored by the client_data rule, and never automatically uploaded. If archive finalization fails, the partial session folder remains available. Debug recording may add overhead and does not record every intermediate neural-network computation or every frame the renderer produces.

Run `python -m unittest discover -s tests -p "test_debug_session.py" -v` to check the archive and privacy fallback without a live client.

### Model readiness before arming

Select weights and click **Load model** while disarmed. The panel loads the CPU model on a worker, reports import/runtime/weights timings, and enables Arm playback and Detailed inspect only after Model ready is displayed. Changing the selected weights invalidates readiness; replacing the file on disk is checked again before arming and at dispatch. The same prepared model is reused across sessions until reloaded. Do not start the fresh solo game until after arming the prepared model. The first actual inference may still have runtime overhead; preparation does not run gameplay or synthetic placements. CLI usage retains its existing loading behavior. Debug archives now include the disarmed preparation timing, although video begins at arm confirmation as before. Initial occupied cells inconsistent with one tetromino now produce a fresh-board synchronization error, distinct from a hidden spawn; the observer does not assume prior lock history or automatically restart the game.

Run `python -m unittest discover -s tests -p "test_model_readiness.py" -v` for readiness and initial-board diagnostic regression tests.

### Passive multiplayer observation and offline replay

The measured Jstris palette distinguishes gray RGB (153,153,153) cells (label 14) from solid tetrominoes (0..6), ghosts (7..13), empty (-1) and unknown (-2). The live passive preview renders and counts gray cells. Gray pixels alone are not proof of a garbage packet or a verified game state. The strict solo observer explicitly stops on this label; it must not erase the gray cells as ghosts or infer a playable multiplayer state. No changes to input control, model observation features or engine rules are made.

Replay either the cropped recorder ZIP or the masked debug-session ZIP with `python -m external_clients.replay_preview <local-archive.zip>`. The offline tool reports decoded and expected frame counts, ghost and gray-cell frame counts, maximum observed gray cells and nine-gray/one-empty rows, frame status counts, and median/p95 classifier-only latency (excludes capture, video decoding, model inference and input). The existing `garbage_observation.infer_garbage_shift` is available for already-separated locked-board snapshots only; it does not infer shifts from active pieces or simultaneous locks/clears. No pending garbage, exact combo/B2B, opponent state or attack attribution is inferred from pixels that do not expose those quantities.

The December 18 debug sample decoded 122/122 frames; 22 frames contained 36 gray cells. The sample and any exported video remain private and are not included in the repository. For actual multiplayer policy evaluation use the existing simulator's BattleMatch/VersusBoard workflows, not the solo external keyboard adapter. The latter remains limited to the project's explicitly authorized solo prototype.

### Human-visible multiplayer policy contract (offline)

For fair policy evaluation, the host may retain authoritative state but must not expose hidden information to the CNN. `tetris_ai.battle_state.build_visible_policy_board(snapshot, model, public_rules)` accepts the 20 visible locked rows, current observed pose, five visible previews, hold state, and optional visible or history-derived combo/B2B, garbage meter total, opponent height/pending, elapsed time and measured rates. Only supply optional fields if the corresponding information is actually shown or defensibly inferred from observations. Supply public rules, not concealed host configuration. The schema rejects extra fields such as packet deadlines, hidden rows, future bag, exact future lock timing and opponent plans.

The existing CNN architecture has no missingness indicators. For an offline compatibility experiment, the adapter uses explicit neutral placeholders for unavailable legacy features, zero-fills unobserved hidden rows, preserves a missing-fields set, and masks exact packet timing and count features. It never invents a timed packet from the visible garbage meter. Projected cancellation/sent features are conditional on the currently visible total and omit future arrivals. These are approximations, not exact state reconstruction; compare model strength under restricted observations before retraining or changing the production encoder. The adapter is only a candidate-evaluation environment, not a transition engine or live external controller. The original simulator and existing solo adapter are unchanged.

Run `python -m unittest discover -s tests -p "test_visible_battle_state.py" -v` for schema and feature masking regression checks. This branch does not implement TBP or a live multiplayer integration; such a host must explicitly support custom bots and enforce the same observation boundary.

### Partial recalibration and optional passive regions

With unchanged screen dimensions, client and window bounds, existing valid rectangles are offered as defaults. Press Enter without drawing to retain the exact old coordinates, or drag and press Enter to replace that rectangle. For a new required rectangle a selection is mandatory. Optional regions can be skipped with Enter or removed with C then Enter. Escape cancels the entire recalibration; the old file is retained until a completed calibration is saved. Existing key mappings and timings are preserved for the same client. Changed geometry requires fresh selections.

Two optional regions follow the original board, hold and five previews: `garbage_meter` and `opponent_board`. Select only the full visible empty vertical garbage meter while establishing its reference, and exclude text, names, avatars and unrelated UI. The passive preview reports the fraction of its twenty row bands whose median RGB has changed from that empty reference. This is not a validated count of incoming lines or packet timing; animations and overlays can also change the meter. Keeping the old selection preserves its original reference. Opponent cells are classified separately in the passive preview; they do not feed live decisions. Skip either region if unavailable. Explicitly selected optional regions are now retained in masked diagnostics, debug video manifests and cropped manual recordings. Inspect archives before sharing because selected pixels can contain unrelated visible content if obscured or miscalibrated.

`reconcile_observed_lock` in `garbage_observation.py` is an offline check for an independently observed landing followed by line clears and an exact garbage shift. It uses the existing locked-board label convention (garbage=7, not the passive palette's 14). It does not infer landing cells, change the live controller, or authorize multiplayer playback. No automatic recovery from a live garbage stop has been added.

Regression tests: `python -m unittest discover -s tests -p "test_calibration_observation.py" -v`.

### Debug decision audit

The opt-in debug archive now records `model_decision` events for the initial choice, the existing post-hold choice and any existing movement replan. Each event includes the visible pre-action board, selected action, selected candidate's exact raw board/scalars/action features passed to batch_predict, observation version, model class/architecture, scores and movement paths of already scored candidates, count of candidates excluded by the existing soft-drop filter, and predicted post-lock board. The audit does not score rejected candidates, change selection, or run additional inference. Architecture-specific internal preprocessing and checkpoint weights are not captured. `placement_comparison` reports original and final predictions versus the verified visible locked board, cell differences, observed hold/queue and combo/B2B. Unverified steps retain the decision and normal stop/video events, but do not invent an observed post-lock board. Audit serialization errors are reported when possible and do not cause retries or changes to input logic.

The legacy live solo environment still uses empty pending queues, zero opponent height/pending, opponent rate 1, zero hidden occupancy, configured placement rate and balanced proxy rules. Optional passive meter and opponent selections are not policy inputs. The offline visible-only contract is not connected to this live path. The diagnostic journal does not change these semantics. Review the archive locally before sharing. Tests: `python -m unittest discover -s tests -p "test_decision_audit.py" -v`.

### Local client data layout

All default external-client calibration profiles, session diagnostics, manual recordings and debug archives now live in the repository-root `client_data/` folder, which is ignored in its entirety. Training/evaluation outputs and the historical default model path under `logs/` are unchanged. Custom `--config` and `--output` arguments still override defaults.

Close the panel and recorder before migrating. From the repository root run `python -m external_clients.client_paths` to preview recognized legacy files, then `python -m external_clients.client_paths --apply` to move them without changing their names or content. The command refuses existing destinations and symbolic links; it does not merge or overwrite data. It handles standard timestamped session directories/ZIPs, recordings directories and calibration JSON variants for both clients. Unrecognized files and all training runs remain untouched. If interrupted, check both folders; the command is not an all-or-nothing transaction. Move existing calibration before relaunching to avoid recalibrating. Retain the original legacy ignore patterns for any files left behind. Tests: `python -m unittest discover -s tests -p "test_client_paths.py" -v`.


### Restricted placement search and verified practice garbage

The existing engine search accepts `allow_soft_drop=False`. In this mode it explores lateral movements and rotations (including existing SRS kicks) and evaluates a hard drop from each reachable pose. This avoids discarding rotated placements merely because the unrestricted search retained a path with a soft drop. Hold candidates use the same restriction. The default training search, native ABI and model feature encoder remain unchanged; the restricted option uses the Python path. No new keyboard movements are enabled.

The solo adapter uses the restricted enumeration. Debug `model_decision` records `search_mode=hard_drop_only` and rotation counts. The old excluded-softdrop count is null because the restricted search does not first enumerate and filter unrestricted candidates.

For permitted local Jstris built-in-bot practice only, explicitly check **Practice garbage** in the panel, or pass `--practice-garbage` with the normal GUI command. Begin from an empty game. After a queue advance, the observer can reconcile an exact visible upward shift of the predicted locked board plus up to twelve newly inserted rows, each containing nine recognized gray cells and one hole. It also verifies the next active shape and hold, and the existing outer observer requires two consistent frames. Alternate landings are accepted only when their resulting observed state and tactical history agree. Already reconciled garbage remains occupied in the CNN's board input. The journal records `garbage_rows_received` and zero-based `garbage_holes`; a comparison against the pre-insertion prediction may differ as a result of the garbage shift rather than a wrong movement.

This option is off by default; it is not for public rooms. It does not infer pending packets or their timing, read client internals, or remove focus, ambiguity, emergency-stop or explicit-arming checks. Unknown colors, lost hidden cells, unexplained changes, garbage shifts during a still-unverified active placement and out-of-scope timing/rules can still stop playback. Incoming meter and opponent board observations remain passive; they are not silently supplied as exact model context. No model weights or training runs are changed.

Regression tests:
```powershell
python -m unittest discover -s tests -p "test_restricted_placement_search.py" -v
python -m unittest discover -s tests -p "test_practice_garbage.py" -v
```

### Round-end diagnostics

A likely dimmed Jstris result overlay is recognized during an active session before queue decoding or movement verification. It stops the session and records `round_end` rather than treating the overlay as garbage or a generic unreadable cell. Recognition is conservative, not an authoritative result/rank detector; other overlays still fail closed. Startup still waits for a fresh game, including when the previous result screen is visible. Raw `placement_comparison` arrays are retained and accompanied by `original_after_garbage` and `final_after_garbage`, which compare predictions after the verified insertion. Hidden-cell loss is never masked by this diagnostic. No input-rate or candidate-selection changes are made. Test: `python -m unittest discover -s tests -p "test_round_end_audit.py" -v`.


### Exact palette acceleration and stage timing

Jstris uint8 RGB classification uses a lazily built 16 MiB lookup table, with the original nearest-color distance calculation retained for other input dtypes. The table preserves the 12-level Chebyshev tolerance, original tie order, black override, ghost/garbage labels and unknown colors. The board classifier gathers exactly the same central 40% samples and applies the same 80% majority threshold in one vectorized NumPy vote. No sampling or verification thresholds are relaxed. This is compiled NumPy work rather than an additional C++ DLL; no new dependencies or native build steps are required.

With Debug mode active, `events.json` and `events.jsonl` include a `stage_timing_summary` for the main session and a separate one for the debug-video worker. Each stage path reports calls, total inclusive wall-clock milliseconds, exclusive `self_ms`, mean, maximum and exception count. Nested paths distinguish movement observation, stable observation, lock verification and planning. Timed operations include desktop screenshot capture, round-overlay checks, board and slot classification, pose validation, queue reads, focus checks, configured keyboard waits, frame polling, landing replay, candidate search, model inference, prediction replay, garbage reconciliation, and background video capture/encoding. Inclusive times overlap with their nested stages; use exclusive times for non-overlapping accounting. Background video and main-session wall times can overlap, so do not add them as serial durations. Independent passive GUI preview work and time spent outside instrumented calls are not separately attributed. The timing collector aggregates in memory and writes only a summary, not one journal event per pixel or guard call. Its summary is emitted even on an ordinary session error; a process crash can still prevent finalization.

The update does not change placement search semantics, keyboard delays, pace limits, required verification, emergency stops, or local-practice restrictions. No training or model weights are modified.

Regression command: `python -m unittest discover -s tests -p "test_observation_profiling.py" -v`.


### Optional capture and inference performance backends

The default GUI and CLI retain Pillow capture, two CPU inference threads, independent passive preview, and full masked debug video. Optional changes are explicit and do not change candidate generation, reaction/keyboard delays, pace ceilings or the requirement for verified observations. Use only in permitted local practice; public rooms are not supported.

Install the optional MSS package with `python -m pip install mss`. First benchmark a static calibrated scene with the GUI/recorder closed:
```powershell
python -m external_clients.benchmark_performance capture --samples 30
python -m external_clients.benchmark_performance inference --model best_models/opens_recovery_20000/model.pth --samples 5
```
Replace the model path with the checkpoint you actually use. The capture benchmark compares Pillow, full-primary MSS and calibrated bounding-region MSS without saving images or sending keys. It reports median/p95/mean latency and exact RGB pixel agreement within selected regions against an initial Pillow capture. Keep the screen static for meaningful agreement. The inference benchmark uses deterministic simulator candidates and the same checkpoint, compares CPU thread counts 1/2/4 and CUDA (if available), includes batch preparation, transfer and output retrieval, and reports top-choice agreement and maximum score differences. A small fixture cannot establish match-wide equivalence or strength.

Example opt-in launch after local validation:
```powershell
python -m external_clients.jstris_visual --gui --capture-backend mss-region --inference-device cuda --pause-passive-preview --debug-events-only
```
MSS needs a valid calibration and matching primary-monitor geometry. Calibration itself remains Pillow-based; region capture returns the same absolute RGB coordinates, with synthetic gray outside the bounding rectangle. No silent fallback on capture/backend mismatch. The optional debug recorder uses its own capture scope and the existing redaction. `--pause-passive-preview` suspends the redundant raw preview during armed/inspect sessions while keeping verified board updates; it resumes on disarm. `--debug-events-only` applies when the Debug mode checkbox is selected: events, placement comparisons, and timing summaries remain, but no video or frame PNGs are collected. For investigating visual recognition errors, omit this option and keep video enabled.

`--inference-device cpu|cuda` and `--inference-threads N` select the runtime before model loading/arming, with CPU and two threads as defaults. CUDA initialization or unsupported models report errors rather than silently falling back. The same selected runtime is used for initial, post-hold and replan scoring. Hardware and checkpoint compatibility require local verification; GPU score rounding can affect near ties. No weights, rewards, training or model architecture are changed.

Regression command: `python -m unittest discover -s tests -p "test_capture_runtime.py" -v`.
