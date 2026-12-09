# Multiplayer Tetris CNN

Train a shared CNN to choose legal placements under varied multiplayer rules and opponents. The engine has 22 rows, but the network sees only the 20 visible rows. Board-summary features also exclude hidden occupancy.

The deliverable is the trained CNN. Search supplies reachable movement sequences; the model chooses placements using the board, queue, hold, combo/back-to-back state, pending garbage, opponent summaries, timing and explicit rules. It uses one-step Double DQN with prioritized replay.

## Layout

Watch two saved models with persistent piece colors and grey garbage:

```powershell
python -m scripts.watch_model_match --first <first-model.pth> --second <second-model.pth> --start-paused
```

In the viewer, **Space** toggles autoplay, **N** advances one player turn plus scheduled opponent responses, and **Q/Escape** exits. Omit `--start-paused` to start automatically. The final board stays visible until dismissed. Colors are display-only and do not change model observations or game rules.

**A** toggles movement animation for both models: hold, horizontal movement, rotations and the drop into place. Add `--animate` to start with animation enabled and `--move-delay-ms 60` to slow it down. Animation uses display copies and does not change match timing, decisions or rewards. Space/N during animation select the mode for the next turn; Q/Escape exits immediately.

Each model has per-game clear counts on screen and in the final terminal summary: singles, doubles, triples, Tetrises, full T-spin singles/doubles/triples, and separate mini clears. Categories are exclusive and use the engine's attack/spin classification. Candidate search and animation previews never increment the live counts. The reusable `ClearCounts` helper is ready for later training integration; training charts are unchanged.

The Windows [Jstris pixel/keyboard prototype](docs/jstris_visual.md) supports calibration, read-only inspection, and bounded solo playback with falling-piece feedback. Live-client calibration and low-gravity verification are required.

The opt-in [combined champion pruning pilot](docs/experiments/combined_pruning.md) preserves both trained branches, compares physically smaller copies, and uses a matched unpruned recovery control.

| Path                            | Purpose                                                                   |
| ------------------------------- | ------------------------------------------------------------------------- |
| `tetris_ai/model.py`          | `MultiplayerCNN`, inference and weight-format checks                    |
| `tetris_ai/rules.py`          | Immutable attack/garbage rules and training profiles                      |
| `tetris_ai/multiplayer.py`    | Two-board matches, cancellation, incoming garbage and heuristic opponents |
| `tetris_ai/ddqn_agent.py`     | Candidate-placement Double DQN                                            |
| `tetris_ai/env.py`            | Search, hold and visible observations                                     |
| `tetris_ai/native/search.cpp` | Optional C++ placement enumeration                                        |
| `tetris_ai/tetris.py`         | Base game and rendering                                                   |
| `tetris_ai/memory_buffer.py`  | Prioritized replay                                                        |
| `run_train.py`                | Mixed-rule training, opponent snapshot pool and resumption                |
| `run_eval.py`                 | Per-profile/per-opponent evaluation and JSON export                       |
| `run_interactive.py`          | Local single-player keyboard practice                                     |
| `tests/`                      | Game, learning and multiplayer regression tests                           |
| `scripts/`                    | Device diagnostics, native build and bounded benchmarks                   |
| `docs/`                       | Training design, experiment details and performance/build instructions    |
| `archive/`                    | Historical reference material                                             |
| `logs/`                       | Weights, full checkpoints and TensorBoard events; ignored by Git          |
| `AGENTS.md`                   | Instructions for future coding agents                                     |

## Setup

Use Python 3.10+. Install a suitable CPU/CUDA PyTorch build, then:

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

TensorBoard 2.20 still imports `pkg_resources`, so `requirements.txt` constrains setuptools to versions below 82. If an existing installation reports `ModuleNotFoundError: No module named 'pkg_resources'`, repair it with `python -m pip install "setuptools<82"` using the same Python interpreter as TensorBoard.

## Train

The opt-in residual-context CNN starts fresh with `--architecture residual_context`. Saved architecture metadata controls evaluation and resume; omitting this option keeps the classic architecture for fresh runs. The bounded architecture experiment is `python -m scripts.run_architecture_experiment --output <new-directory>` (100k placements followed by comparison matches). Monitor the current run with `python -m tensorboard.main --logdir logs/residual-context-20261202/training --port 6014`. See [the architecture protocol](docs/training.md#residual-context-architecture-experiment).

A pilot run with mixed profiles, varied garbage timing/messiness and mixed opponents:

```powershell
python run_train.py --steps 100000 --profile mixed --opponent mixed --vary-rules --save-every 10000
```

The default device is CUDA when available. Inspect pilot evaluation before committing to a multi-million-step run. `--steps` counts learner placements. The exploration schedule now reaches epsilon 0.1 at 50,000 placements and 0.05 at 100,000, controlled by `--epsilon-decay-steps` and `--epsilon-final-steps`. A 10,000-step pilot still tests early learning, not convergence.

A short CPU pipeline check:

```powershell
python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --max-pieces 3 --output logs/smoke
```

See [training design and experiments](docs/training.md) for the v4/v5 comparison, reward shaping, teacher guidance, validation metrics and checkpoint selection.

The controlled opponent-diversity pilot uses `python -m scripts.run_opponent_pilot --output <new-experiment-directory>` to continue the preserved V4 final training state for 25k steps per branch, then evaluate both branches and the baseline. It requires the local preserved repertoire. See the fixed-opponent section in [training design](docs/training.md) for the explicit `--branch-opponents` resume option and protocol.

V6 tests a lower learning rate on the same continuation: `python -m scripts.run_opponent_pilot --v6 --output <new-experiment-directory>`. It preserves the CNN architecture, uses the completed mixed run as the reference, validates every 5k placements and saves the best full training state. See [the V6 protocol](docs/training.md#v6-lower-learning-rate-continuation). Monitor the current experiment with `python -m tensorboard.main --logdir logs/cnn-v6-low-lr-20261201/training --port 6010`.

The follow-up replay-retention pilot uses `python -m scripts.run_opponent_pilot --retention --output <new-experiment-directory>` to continue V4 for 10k placements with 20% retained source replay. It compares matched 110k endpoints afterward. See [the retention protocol](docs/training.md#source-replay-retention-pilot). Monitor it with `python -m tensorboard.main --logdir logs/replay-retention-20261201/training --port 6011`.

## Training profiles

The revised preference-teaching run uses `python -m scripts.train_search_preferences --output <new-directory>` and reuses the saved search examples. Monitor the current run with `python -m tensorboard.main --logdir logs/search-preferences-20261202/training --port 6013`. It evaluates matches only after improving held-out imitation; see its `selection.json` and `status.json`.

The search-guided experiment pair is launched with `python -m scripts.run_search_experiments --output <new-directory>`. It compares a CNN taught by preview-limited local search with the same CNN after a short RL continuation. Follow `logs/search-guided-20261202/status.json` and `stdout.log`; the supervisor runs all phases sequentially. See [search-guided experiments](docs/training.md#search-guided-experiment-pair) for scope and budgets.

These are **generalized training configurations, not exact TETR.IO, Jstris or Puyo Puyo Tetris implementations**. Configure tables in `tetris_ai/rules.py`.

| Profile      | Intended variation                                                          |
| ------------ | --------------------------------------------------------------------------- |
| `balanced` | Moderate combo bonuses, 2-second garbage delay, cap 8, clear-based blocking |
| `combo`    | Stronger consecutive-clear bonuses, 2.5-second delay, messier garbage       |
| `pressure` | 0.75-second delay, cap 12, no clear-based blocking, cleaner garbage         |

Rules configure ordinary clears, full/mini T-spins, combo bonuses, back-to-back bonus, additive perfect-clear bonus, garbage delay, per-lock insertion cap, blocking and hole-change probability. Combo-table indices count consecutive clears after the first; the final entry saturates. No-clear placements reset combo but preserve back-to-back; ordinary clears break back-to-back.

All varying rule values are included in the observation, not just a profile ID. `--vary-rules` slightly varies timing and messiness around a coherent profile. Pending amounts and arrival times are observable; future garbage holes are sampled when garbage arrives and are not exposed to the CNN.

## Timing and scope

Each learner placement advances `1 / --player-pps` simulated seconds (default 1). Opponent turns use a rate accumulator and occur after the learner lock. Attacks cancel pending garbage before due packets are inserted; line clears may block insertion according to the profile. This is an explicit coarse placement-clock model with a player-first ordering, **not frame-accurate gravity, movement speed or lock delay**. APM reports simulated time, not wall-clock inference speed.

Movement uses the shared 90-degree SRS-style search. Different final spin-eligible paths remain separate candidates even when they produce identical boards. Exact kick-exception T-spin classification, 180-degree rotations, all-spin mechanics, game-specific back-to-back charge/multipliers, and native client input/screen adapters remain outside this implementation. Transfer to a particular client must be tested; broad training does not guarantee compatibility or strong play.

Search still uses hidden rows for legal collisions, so available actions can indirectly reveal engine constraints even though hidden cells are not network inputs. Current candidate observations represent the placement before incoming garbage insertion; pending-garbage context informs the value estimate, and replay's next candidates reflect the actual post-garbage board.

## Evaluate

Quick visual check of one match:

```powershell
python run_eval.py logs/<run>/model_final.pth --profile balanced --opponent balanced --episodes 1 --render
```

Full matrix (20 matches for each of 3 profiles x 3 heuristic opponents = 180 matches):

```powershell
python run_eval.py logs/<run>/model_final.pth --episodes 20 --seed 1000 --max-pieces 1000 --output logs/evaluations/report.json
```

Each game reports outcome, pieces, cleared lines, generated/sent/cancelled/received garbage, attack per piece and attack per simulated minute. Summaries are separate for each rules/opponent pair. Capped matches are reported separately and never counted as wins. Use identical seeds, speeds and caps when comparing models. Evaluation currently benchmarks against fixed heuristics; the training snapshot pool is not a substitute for external opponents or held-out client rules.

Compare a small, explicit selection of checkpoints on identical games (weights only):

```powershell
python run_eval.py logs/<old-run>/model_final.pth logs/<new-run>/model_best.pth --episodes 20 --seed 30000 --max-pieces 300 --output comparison.json
```

With two models and the default full matrix, this runs 360 games; use `--opponent balanced --episodes 5` for a smaller diagnostic sample. One-model JSON output remains a list of games. Multiple-model output contains each model's summary and games. Evaluation supports `--device cpu|cuda` and `--threads`; use the same device for close comparisons because numerical rounding can change near-tied choices.

## Performance and C++ search

C++ accelerates legal-placement enumeration; rules, observations and CNN learning stay in Python. Training and evaluation use the compiled module automatically when available. Use `--search-backend python` for the fallback or `--search-backend native` to require C++.

See [performance and native search](docs/performance.md) for compiler setup, build commands, parity checks and reproducible benchmarks.

## Save and resume

New runs get unique directories. `model_stepN.pth` and `model_final.pth` contain **format-version 4 recovery-trained weights by default**, or version 5 when explicitly selected. `checkpoint_latest.pt` additionally stores optimizer, target CNN, replay, both boards, pending packets, timing, candidates, RNG state, opponent snapshots, the active frozen opponent, pending metric averages and teacher state. `config.json` records the effective experiment settings.

With validation enabled, `--save-best-checkpoint` also preserves `checkpoint_best.pt` whenever validation improves; `best_checkpoint.json` identifies its step. This full state supports continuation from the selected best rather than only the latest step. Ordinary resumption keeps the saved learning rate and validation settings; controlled changes require an explicit branch configuration.

```powershell
python run_train.py --resume logs/<run>/checkpoint_latest.pt --steps 5000000
```

`--steps` is the desired total. Resumption restores training and match settings; output defaults to a new directory. Use the same device for reproducibility. Full checkpoints contain Python objects: load only trusted local files. Version-3 multiplayer weights remain evaluable through the legacy observation path; preserve the diagnosed pilot for comparison. Old training checkpoints/replay cannot resume into version 4 because reward and observation semantics changed. Start fresh. Legacy raw/version-2 saves remain unsupported. Earlier incompatible historical saves were removed at the user's request; TensorBoard logs remain as historical records.

## Play and monitor

```powershell
python run_interactive.py
tensorboard --logdir logs
```

Single-player controls: A/D move, S soft drop, Q/E rotate, Space hard drop, C hold, Escape exit. A human-versus-bot UI and external game integrations are not yet provided.

## Attribution

Originally based on [nlinker/tetris-ai-python](https://github.com/nlinker/tetris-ai-python). Preserve upstream attribution and verify upstream licensing before redistribution.

### No-pressure stacking diagnostic

Run one unassisted game with no incoming garbage or opponent termination:

```powershell
python -m scripts.evaluate_no_pressure logs/repertoire/v4_v5_baseline_20261201/v4_final.pth --max-pieces 2000 --seed 77000 --device cuda --output logs/diagnostics/no-pressure-new
```

Use a new output directory. Add `--render` for movement playback. Results and per-placement board health are saved as JSON and JSONL. The opponent context stays empty at nominal 1 PPS; the usual clock advances. Reaching the cap does not establish indefinite survival.

### Overnight controlled experiments

```powershell
python -m scripts.run_overnight_experiments --output logs/overnight-stacking-small-20261203
```

Use a new output directory. The supervisor runs 180 capped stacking/pressure games and selected failure probes, then fresh 100k-step `classic_small` training, then matched 99-game panels. Only one workload runs at a time; a failed stage stops the queue. `status.json` tracks stages and child PID. Diagnostic results are in `diagnostics/results.json`; training graphs are under `training/`.

`classic_small` changes only the classic CNN board projection from256 to128 units; the convolution stack and128-unit output branches stay unchanged. The architecture is checkpoint-tagged; ordinary resume cannot switch architectures.

```powershell
python -m tensorboard.main --logdir logs/overnight-stacking-small-20261203/training --port 6015
```

### Longer recovery training and experimental planning

```powershell
python -m scripts.run_recovery_long --output logs/recovery-long-new
python -m tensorboard.main --logdir logs/recovery-long-20261203 --port 6016
```

The supervisor continues original V4 from100k to300k in two sequential arms: control and progressively harder legal recovery starts. Both preserve optimizer/replay and save intermediate weights and best full states. Check `status.json` before starting another copy.

The separate bag-aware planner is opt-in and is not used in these training runs:

```powershell
python -m scripts.evaluate_bag_search logs/repertoire/v4_v5_baseline_20261201/v4_final.pth --output logs/diagnostics/planner-new.json --max-pieces 50 --depth 7 --width 2 --root-width 3 --scenarios 2 --device cpu
```

Depth supports1-14 placements. This is a sampled beam-search prototype requiring public history from a known initial bag boundary; it handles visible preview and hold without reading the private bag. It simulates existing garbage packets but not future opponent attacks. Sample-specific future decisions may be optimistic. It is not yet a demonstrated gameplay improvement.

### Reactive search during evaluation

```powershell
python run_eval.py logs/repertoire/v4_v5_baseline_20261201/v4_final.pth --planner bag --planner-depth 7 --planner-width 2 --planner-root-width 3 --planner-scenarios 2 --episodes 1 --profile balanced --opponent balanced --max-pieces 100 --device cpu --threads 1 --output logs/diagnostics/reactive-game.json
```

Add `--render` for movement playback. Search assumes no new opponent actions during its rollout, resolves packets already visible to the player, and rebuilds after each real placement. Opponent-board summaries are explicitly masked; existing weights were not trained with this mask. For a comparable greedy baseline, replace the planner options with `--opponent-blind`. Default evaluation and the active training queue are unchanged. Larger depths/widths/scenario counts increase computation; the planner is experimental.

### Opponent-blind piece encoding experiment

`--architecture blind_onehot` and `--architecture blind_piece_mask` train fresh opponent-blind CNNs with shared piece encoders. Both remove opponent-derived summaries and distinguish empty hold from unknown previews; raw observation transport remains4 by default, with architecture-tagged checkpoint compatibility. Old replay cannot be resumed into these architectures.

```powershell
python -m scripts.run_piece_encoding_experiment --output logs/piece-encoding-new --after logs/recovery-long-20261203/status.json
python -m tensorboard.main --logdir logs/piece-encoding-20261203 --port 6017
```

Check the existing `logs/piece-encoding-20261203/status.json` before launching another copy. The supervisor waits for the current recovery experiment to finish, trains each encoding for100k steps sequentially, then evaluates final and distinct best checkpoints. Existing training and saved models remain unchanged.

### DQN population pilot

```powershell
python -m scripts.run_dqn_pbt --output logs/dqn-pbt-new
```

Starts six learners from preserved V4's full100k state, two independent seeds per learning rate (`1e-4`, `3e-5`, `1e-5`). Four10k rounds run sequentially. Matched18-game heuristic evaluations protect the top half; a donor needs at least three more wins and three fewer losses to replace a bottom-half learner. Replacement copies online/target networks, Adam, replay/priorities and aligned exploration/update state, keeps recipient randomness, and resets its match before collecting new transitions. Only learning rate mutates; V4's original observations, rewards, opponents and teacher/recovery controls remain unchanged.

The original V4 starts as protected champion. Separate99-game source/champion confirmation follows on seeds94000–94002; selection uses93000–93001. Neither panel automatically promotes a model. Check the output's `status.json` for live progress. Keep at least15GiB free at launch. Obsolete full states inside this new run are pruned only after their successors save; weights, results, six latest full states and any new champion state remain. `pruned_states.jsonl` records removals. No historical checkpoints are pruned.

### PPO training commands

PPO is an independent learner using the classic CNN, opponent-blind inputs, a policy over legal placements and a state-value head. It uses fresh on-policy rollouts without a DQN replay buffer or teacher moves. Piece-encoding experiments are deferred.

```powershell
python run_ppo.py --steps 100000 --device cuda --threads 4 --search-backend native --output logs/ppo-new
python run_ppo.py --resume logs/ppo-new/checkpoint_latest.pt --steps 200000 --device cuda --output logs/ppo-resumed
python run_eval.py logs/ppo-new/model_final.pth --episodes 2 --profile balanced --opponent balanced --max-pieces 300
python -m tensorboard.main --logdir logs/ppo-classic-20261203/training --port 6018
```

Inspect experiment status and live processes before launching another run. PPO checkpoints are not DQN-resumable. Validation/save happen at completed rollout boundaries, approximately every10k steps, and at completion; full checkpoints restore the environment, optimizer and RNGs. PPO logits are not Q-values and cannot be used with the existing Q-based `--planner bag` option.

Ordinary resumption restores the saved learning rate. To deliberately branch at a different rate while preserving Adam moments, add `--branch-learning-rate 3e-5` with `--resume`. The saved branch then resumes at that rate without another override.

The controlled three-rate sweep starts each arm from the original PPO100k full checkpoint, trains to120k at `1e-4`, `3e-5` or `1e-5`, then evaluates the source and final endpoints sequentially:

```powershell
python -m scripts.run_ppo_lr_sweep --output logs/ppo-lr-new
```

Check `status.json` under that output for progress; TensorBoard can use the same output root. The sweep changes only learning rate and does not perform PBT copying or promotion.

The six-member PPO PBT experiment starts from the preserved 100k full checkpoint, with two independently seeded members at each tested learning rate. It trains each member sequentially to 140k, performs matched selection every 10k, and runs a separate 99-game confirmation against the original PPO100k source:

```powershell
python -m scripts.run_ppo_pbt --output logs/ppo-pbt-new
```

Check `status.json` for progress. Exploitation copies model and Adam state only into clearly weaker bottom-half members; recipient RNG streams are retained. The final confirmation panel uses new seeds and does not automatically promote a model.

To audit KL early stopping on one shared rollout from a trusted full checkpoint:

```powershell
python -m scripts.diagnose_ppo_kl --checkpoint logs/ppo-classic-20261203-continue200k/checkpoint_latest.pt --output logs/ppo-kl-new --device cuda
```

This compares the unchanged minibatch gate with exact full-action, full-rollout KL checks when that gate triggers. Both arms restore the same model, Adam state and minibatch order. It evaluates baseline and both updated policies on the same 18 heuristic matches (seeds 86000–86001, three rules and three opponents, cap 300). Results include each rule/opponent combination. This is a single-update diagnostic, not evidence of long-run strength; production training retains its original gate. Use `--seed` to select a different evaluation seed range.

Evaluation win rate is wins/(wins+losses), excluding caps and draws. With no decided games it is JSON null and omitted from TensorBoard. `win_rate_decided` explicitly names this convention; `win_fraction_all` preserves wins/all-games as a separate diagnostic. Historical TensorBoard `win_rate` events used wins/all-games. Checkpoint-selection scores and PBT count-based gates remain unchanged for compatibility. To derive comparable historical graphs without rewriting records:

```powershell
python -m scripts.backfill_decided_win_rate --run logs/dqn-pbt-20261204 --output logs/dqn-pbt-20261204/decided_win_rates --watch
```

The DQN PBT pilot inherits V4 validation every25000 steps and also validates at every10000-step segment endpoint; therefore125k is an additional scheduled validation, not an extra training segment or PBT replacement round.

PBT-focused final validation (eight frozen candidates,330 games each, sequential; no training):

```powershell
python -m scripts.run_final_validation --output logs/final-validation-new
```

Use `status.json` for progress, `progress_summary.json` for completed panels and `analysis.json` for the final matched comparison. The default95000-series seeds are now reserved for this run and become inspected when used.

# One-hot DQN PBT continuation

The opt-in `context_spatial_v2` and `champion_residual_v2` architectures, migration commands, JSON presets, compatibility checks and benchmarks are documented in [Context-Spatial integration](docs/experiments/context_spatial_v2/README.md). Existing architectures remain the defaults. Residual migration preserves the source policy initially and uses a frozen champion plus a trainable correction; it is a weights-only fresh start, not a full-state continuation. The standalone full-architecture experiment is supervised by `scripts.run_context_standalone`; inspect `logs/context-spatial-full-20261206/status.json` for live state. Charts: `python -m tensorboard.main --logdir logs/context-spatial-full-20261206/charts --port 6007`.

[Best models](best_models/README.md) explains the curated archive and periodic completed-run cleanup commands. Archived files are immutable hard links; use a new training output directory when continuing them.

An independent linear-policy experiment uses cross-entropy search to tune the existing five heuristic coefficients (no CNN or reward changes):

```powershell
python -u -m scripts.optimize_linear_policy --output logs/linear-policy-cem-20261205
```

It waits for `logs/champion-tournament-20261205/status.json` to complete, then runs12 candidates across6 generations against the three heuristic styles. The hole penalty is fixed at1 to remove positive-scale redundancy; the other four positive ratios are searched in bounded log space. `best_policy.json` stores the selected five weights; it is a linear-policy artifact, not a CNN checkpoint. Selection uses separate heuristic-only games. Final panels compare the selected policy and original balanced weights against all3 heuristics plus the7 tournament CNNs, with equal1pps, swapped seats and separate W/L/caps. Status, protocol and full game records live in the output directory; original heuristics are unchanged.

The newer short ranked pilot uses three protected champions with **3/2/1 total descendants**, including one unchanged-rate descendant per champion. It warm-starts all sources with empty replay and fresh Adam, uses rates `3e-6 / 1e-5 / 3e-5`, and runs two 5k-placement rounds per learner. Updated frozen CNNs occupy25% of training matches; mixed heuristics fill the rest. Source models are preserved, and top-three full states are archived before pruning obsolete states created within the new run.

```powershell
python -u -m scripts.run_ranked_pbt --output logs/dqn-ranked-pbt-20261205
python -m tensorboard.main --logdir logs/dqn-ranked-pbt-20261205/charts --port 6007
```

Use a new output directory. `status.json` records progress; `protocol.json` records selection, opponents and confirmation. Each learner has a continuous chart directory. External mixed-opponent selection appears under `validation_selection`; complete games remain in evaluation JSON files.

DQN training charts now use actual rolling averages over the last100 completed episodes. Set `--episode-window 1000` for a longer window; resume retains the saved window unless explicitly overridden. `last_100_episodes/win_rate` is wins/(wins+losses); caps are separate and all-cap windows have no defined win rate. Early windows use the available episodes; the context group reports the count and guided/recovery/CNN fractions. Attack per piece is total sent/total placements. Learning diagnostics average actual optimizer updates within that episode window; rewards average actual placements. Throughput covers timed learner turns, excluding evaluation/startup. Epsilon and learning rate remain instantaneous controls; validation is unsmoothed and separate. Raw per-game tags, duplicate damage/minute and category-by-opponent chart proliferation are removed from new DQN event streams. Historical events are untouched; use TensorBoard smoothing0 for these already averaged charts.

`--tensorboard-dir <directory>` optionally separates charts from checkpoints. Rolling history and the unfinished episode's accumulators are checkpointed; PBT copying resets the chart window so donor and recipient behavior are not mixed. These logging changes do not change rewards or learning targets.

Run the six-learner continuation from the three converted full checkpoints:

```powershell
python -u -m scripts.run_dqn_pbt --onehot --output logs/dqn-onehot-pbt-20261205
```

Use a new output directory. Two independently seeded branches per source start at learning rates `1e-5` and `3e-5`; training runs sequentially on the GPU. Rounds end at 150k, 160k, 170k and 180k absolute steps. The 130k source gets 20k placements before the first round; the 140k sources get 10k. Existing PBT exploitation gates and rate mutations remain unchanged. Original converted checkpoints remain protected. Progress is recorded in `status.json`; final confirmation compares all three sources and the selected champion.

```powershell
python -m tensorboard.main --logdir logs/dqn-onehot-pbt-20261205 --port 6007
```

# Project instructions

## Goal and current baseline

- Build a strong multiplayer Tetris CNN with purposeful offense, safe recovery and adaptable tactics, not just passive survival.
- Current user-selected baseline: `best_models/combined_prune25_55k_20261208/model.pth`; preserve the 5k pruned champion as an alternative. Verify local paths and manifest before use. Architecture: `combined_pruned_v1`, with inherited classic and Context-Spatial branches.
- Prefer inherited weights, ranked PBT and tactical curricula over expensive scratch training. Prioritize hole prevention, efficient downstacking and consistent offensive setup construction. Named tactics are opt-in curriculum work; preserve unconventional viable strategies and teach safe abandonment.
- Historical experiments and seed usage: [docs/experiment_history.md](docs/experiment_history.md). Read only relevant sections when needed; do not load the entire history by default. Historical instructions to launch or continue experiments are not current authorization. Verify live run status locally.

## Organization

- Root: permanent CLI entry points. `tetris_ai/`: reusable implementation. `scripts/`: disposable experiment runners. Permanent code and tests should not depend on disposable scripts; extract shared helpers before deleting them.
- `best_models/`: protected model archive; `logs/`: local run artifacts; `tests/`: regression tests; `docs/`: methods and experiment history.
- Generalize existing code before adding another hardcoded runner. Keep README and CLI help synchronized. Avoid unnecessary class/module renames because full checkpoints serialize Python objects.

## Model and training safety

- Never overwrite archived weights or hard links, delete user checkpoints, or disturb an active training process without explicit authorization. Use new output directories; verify archive hashes. Inspect filenames/configs before loading large replay states. Load only trusted full checkpoints.
- Preserve legacy loaders, architecture tags, observation versions, `model_config`, optimizer/replay compatibility and model behavior. Reject incompatible resume/copy. Do not silently change rewards, observation semantics, discount, replay, target synchronization or training controls.
- One-step Double DQN: online network selects next legal candidate; target network evaluates it. Do not silently substitute afterstate or multi-step targets.
- Distinguish weights-only restart (step 0, fresh Adam/replay, target=online) from full-state resume. Ranked PBT copies online/target/Adam/replay exactly, preserves recipient streams on exploitation and resets match/logging windows. Align target-sync phase; use matching model configs and frozen opponent pools. Preserve source models and selected champions before scoped cleanup.
- No long training, live-client playback or automatic promotion without explicit request.

## Engine and learning invariants

- Engine: 22 rows, CNN and board health: 20 visible rows. Keep candidate prediction, fast placement and legal movement playback equivalent; retain spin-eligible paths, SRS kicks and hold legality.
- Keep varying rules in observations; generalized profiles and placement clock are not exact client implementations. Preserve garbage delay/caps/blocking, combo/B2B, perfect clears and `generated = cancelled + sent`.
- Long-term policy should be opponent-blind. Legacy v4/v5 include opponent height/pending/rate; do not silently remove them. Bag planning masks these fields, assumes no future opponent moves, resolves known pending packets and replans every placement.
- Recovery shaping: `gamma*Phi(next)-Phi(current)`, visible cells only, terminal potential zero including caps. Do not clip shaping differences. Separate base and recovery rewards; log optimizer metrics only on actual updates. Recovery starts use legal garbage insertion; teacher transitions must be real and teacher disabled in evaluation.
- Full resume restores boards, RNG, packets, timing, opponent pool, replay, optimizer, target, teacher and metric accumulators.

## Evaluation and verification

- Report wins/losses/caps/draws separately; decided win rate = W/(W+L), undefined if no decided games. Keep historical selection score semantics unless explicitly changed.
- Use matched seeds, rules, opponents and swapped CNN seats. Keep independent confirmation seeds; previously inspected seeds are development data. Report uncertainty and limitations; smoke tests do not establish strength.
- Measure attack bursts, preparation cost, inaccessible holes, recovery and setup abandonment alongside match outcomes. Do not add tactic/burst rewards silently.
- Run relevant tests, then `python -B -m unittest discover -s tests -v`. For integration use a bounded CPU smoke in a new temporary output:
  `python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output <temporary-directory>`
- Verify model loading, short resume and legal match playback after relevant changes. State tests actually run and any limitations.

## External visual client

- Jstris adapter is a bounded solo prototype; no public matches, browser internals or network interception. Explicit arming/playback only; stop on focus loss, ambiguous state or emergency key. Observe queue changes, cancel stale input and replan; no automatic restarts or catch-up bursts. Gravity and real-client reliability remain unverified. See docs/jstris_visual.md when working on this component.
