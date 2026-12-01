# Multiplayer Tetris CNN

Train a shared CNN to choose legal placements under varied multiplayer rules and opponents. The engine has 22 rows, but the network sees only the 20 visible rows. Board-summary features also exclude hidden occupancy.

The deliverable is the trained CNN. Search supplies reachable movement sequences; the model chooses placements using the board, queue, hold, combo/back-to-back state, pending garbage, opponent summaries, timing and explicit rules. It uses one-step Double DQN with prioritized replay.

## Layout

| Path | Purpose |
| --- | --- |
| `tetris_ai/model.py` | `MultiplayerCNN`, inference and weight-format checks |
| `tetris_ai/rules.py` | Immutable attack/garbage rules and training profiles |
| `tetris_ai/multiplayer.py` | Two-board matches, cancellation, incoming garbage and heuristic opponents |
| `tetris_ai/ddqn_agent.py` | Candidate-placement Double DQN |
| `tetris_ai/env.py` | Search, hold and visible observations |
| `tetris_ai/tetris.py` | Base game and rendering |
| `tetris_ai/memory_buffer.py` | Prioritized replay |
| `run_train.py` | Mixed-rule training, opponent snapshot pool and resumption |
| `run_eval.py` | Per-profile/per-opponent evaluation and JSON export |
| `run_interactive.py` | Local single-player keyboard practice |
| `tests/` | Game, learning and multiplayer regression tests |
| `scripts/` | Device diagnostics and bounded training benchmarks |
| `archive/` | Historical reference material |
| `logs/` | Weights, full checkpoints and TensorBoard events; ignored by Git |
| `AGENTS.md` | Instructions for future coding agents |

## Setup

Use Python 3.10+. Install a suitable CPU/CUDA PyTorch build, then:

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

TensorBoard 2.20 still imports `pkg_resources`, so `requirements.txt` constrains setuptools to versions below 82. If an existing installation reports `ModuleNotFoundError: No module named 'pkg_resources'`, repair it with `python -m pip install "setuptools<82"` using the same Python interpreter as TensorBoard.

## Train

A pilot run with mixed profiles, varied garbage timing/messiness and mixed opponents:

```powershell
python run_train.py --steps 100000 --profile mixed --opponent mixed --vary-rules --save-every 10000
```

The default device is CUDA when available. Inspect pilot evaluation before committing to a multi-million-step run. `--steps` counts learner placements. The exploration schedule now reaches epsilon 0.1 at 50,000 placements and 0.05 at 100,000, controlled by `--epsilon-decay-steps` and `--epsilon-final-steps`. A 10,000-step pilot still tests early learning, not convergence.

A short CPU pipeline check:

```powershell
python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --max-pieces 3 --output logs/smoke
```

### Controlled experiment: remove self-play

The 100,000-step recovery pilot learned occasional clears and attacks but still lost all nine diagnostic games. The next experiment keeps its architecture, reward, mixed rules, heuristic mixture, recovery starts, teacher settings and exploration schedule. Only frozen-CNN opponents are removed:

```powershell
python run_train.py --steps 100000 --seed 42 --profile mixed --opponent mixed --vary-rules --self-play-every 0 --self-play-probability 0 --save-every 10000 --eval-every 25000 --eval-episodes 5 --eval-seed 20000 --eval-max-pieces 300
```

Start fresh for this comparison. `--resume` deliberately restores the old experiment settings, including self-play. Validation runs 15 unassisted games every 25,000 placements: five seeds per profile against the balanced heuristic. It writes `validation/stepN.json`, TensorBoard `validation*` metrics and a weight snapshot. A final validation also runs when the requested total is not an interval boundary. Validation does not advance the training match or consume training RNG state.

`model_best.pth` is selected by validation win rate, then median survival, then mean sent garbage. Capped matches remain separate from wins. This selection rule favors consistency when all checkpoints lose; inspect per-profile results and attack counts too. Resuming preserves the selection history and copies the best weights when they are alongside the checkpoint. Keep those files together when moving a run.

Monitor median pieces, zero-clear fraction and peak holes alongside wins and attacks. `opening_q_bias` compares the first base Q estimate to that game's discounted base return; `terminal_q_mae` compares the last estimate to the terminal base reward. These are diagnostics for the evaluated opponent/seed distribution, not proof that a network or target formula is defective. Training also splits episode metrics by heuristic style versus frozen CNN, with guided/recovery/unassisted categories retained.

Use seeds 20000–20004 for checkpoint selection; reserve a different range, such as 30000–30019, for the final test. Do not keep tuning against that final test set. A single training seed cannot establish a reliable improvement; repeat a promising experiment with additional training seeds before scaling it up.

Training samples a rules profile and opponent style per match. Heuristic opponents have their own boards and use balanced, aggressive or defensive preferences; their relative placement rates are 1.0, 1.3 and 0.8. Their attacks are generated by actual clears, not arbitrary damage packets.

Every 10,000 steps, training snapshots the online CNN into a bounded pool. Once snapshots exist, 30% of newly started matches use a frozen earlier CNN as the opponent. `--self-play-every 0` disables snapshots; `--pool-size` and `--self-play-probability` control the mixture. Frozen opponents remain fixed for the match.

The base multiplayer reward remains +10 for a win, -10 for a loss, and zero terminal reward for a simultaneous draw or match cap. Intermediate attack/defense reward is `min(1, 0.05 * outgoing_lines + 0.025 * cancelled_lines)`. Cancelled and outgoing lines are disjoint. There is no raw line-clear or survival bonus.

## Recoverability and guided experience

The diagnosed first pilot received almost no positive feedback. New training therefore adds bounded potential-based recoverability shaping:

```text
Phi(board) = -min(4, 0.04 * holes + 0.005 * covering_blocks_above_holes
                    + 0.015 * max(0, visible_height - 12)^2)
extra_reward = recovery_weight * (discount * Phi(next_board) - Phi(current_board))
```

Only visible cells enter this calculation. Clean stacks below height 13 have zero cost; holes and their burial depth matter more than keeping every column low. The default `--recovery-weight` is 1; 0 disables it. Terminal potential is zero for losses, wins, draws and explicit match caps. This makes the discounted shaping rewards telescope to a constant for a fixed initial state instead of letting the agent farm reward by damaging and repairing its board. The loss remains negative even after terminal correction. Coefficients are an initial experiment, not a proven optimum.

Version-4 observations append the current weighted potential, shared by all candidates at a decision, so the CNN can represent the shaped Q-value offset. Raw shaped Q values should not be compared directly to version-3 Q values: `base_q = shaped_q + current_weighted_potential` is also logged.

By default, 30% of training matches begin with 2?4 garbage rows inserted through the real garbage mechanism on both boards (`--recovery-probability`). These are reachable recovery states, not hand-edited stacks or favorable piece queues. Separately, 25% of matches use the defensive heuristic for at most their first 32 learner placements (`--teacher-probability`, `--teacher-steps`). Those actual transitions enter the same one-step off-policy replay; the CNN is not given fake rewards or heuristic Q targets. The rest of each match returns to epsilon-greedy behavior. This supplies examples of useful placement and clearing before the CNN can discover them reliably.

Evaluation always starts from empty boards and uses the CNN alone. Neither teacher actions nor recovery-start advantages affect reported evaluation wins. Use zero recovery/teacher probabilities for controlled ablations.

Optimizer metrics are interval averages over real updates. Before warmup, only `training/updates=0` is emitted; Q/loss/TD values are not fabricated. Charts include actual Huber loss, TD error, target mean, shaped Q and base Q, plus separate base/recovery rewards. Episode metrics track peak holes/height and split guided, unguided recovery, and unassisted empty-board matches. Inspect unassisted episodes and fixed-seed evaluation to judge learning, rather than improvements caused by teacher assistance.

Replay stores a chosen candidate with its immediate reward and the next legal candidate set. Online selection and frozen-target evaluation are separated. Memory capacity defaults to 10,000 transitions because candidate sets are larger than individual observations.

## Opt-in version-5 observation test

The architecture/state audit found two version-4 ambiguities: a mini-spin single and an ordinary single could have identical CNN inputs despite different resulting back-to-back states; pending queues with equal totals and earliest arrivals could deliver different amounts at the next lock.

`--observation-version 5` adds 12 scalar features (64 total): resulting combo/back-to-back, mini/full-spin clear flags, predicted cancellation and outgoing damage, garbage due and inserted at the upcoming lock, total pending afterward, and cumulative due amounts at three later placement horizons. Current weighted potential remains the last feature. The visible board stays 20 rows; no future garbage holes or enemy moves are revealed. The existing CNN layers and base reward are unchanged apart from accommodating the additional inputs.

Immediate projections respect the actual learner/enemy lock clock, cancellation order, insertion cap, and clear-based blocking. Later horizons summarize currently pending packets after this action's cancellation; they do not simulate future actions or new attacks. This fixes the reproduced ambiguities without claiming a completely observable multiplayer state.

Defaults remain version 4 to preserve the ongoing self-play ablation. To run a bounded v5 pipeline check:

```powershell
python run_train.py --observation-version 5 --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --max-pieces 3 --self-play-every 0
python -B -m unittest discover -s tests -p test_observation_v5.py -v
```

V5 weights/checkpoints are explicitly marked version 5. Evaluation chooses the matching encoding automatically; versions 3 and 4 remain evaluable. Resume restores version 4 or 5 and rejects an explicitly conflicting version. V4 replay cannot be converted into v5 by a resume flag: a v5 learning comparison needs a fresh run with the same training budget and validation seeds. Passing these regression and pipeline tests is not evidence of improved playing strength.

## Training profiles

These are **generalized training configurations, not exact TETR.IO, Jstris or Puyo Puyo Tetris implementations**. Configure tables in `tetris_ai/rules.py`.

| Profile | Intended variation |
| --- | --- |
| `balanced` | Moderate combo bonuses, 2-second garbage delay, cap 8, clear-based blocking |
| `combo` | Stronger consecutive-clear bonuses, 2.5-second delay, messier garbage |
| `pressure` | 0.75-second delay, cap 12, no clear-based blocking, cleaner garbage |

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
python run_eval.py logs/<run>/model_final.pth --episodes 20 --seed 1000 --max-pieces 1000 --output evaluation.json
```

Each game reports outcome, pieces, cleared lines, generated/sent/cancelled/received garbage, attack per piece and attack per simulated minute. Summaries are separate for each rules/opponent pair. Capped matches are reported separately and never counted as wins. Use identical seeds, speeds and caps when comparing models. Evaluation currently benchmarks against fixed heuristics; the training snapshot pool is not a substitute for external opponents or held-out client rules.

Compare a small, explicit selection of checkpoints on identical games (weights only):

```powershell
python run_eval.py logs/<old-run>/model_final.pth logs/<new-run>/model_best.pth --episodes 20 --seed 30000 --max-pieces 300 --output comparison.json
```

With two models and the default full matrix, this runs 360 games; use `--opponent balanced --episodes 5` for a smaller diagnostic sample. One-model JSON output remains a list of games. Multiple-model output contains each model's summary and games. Evaluation supports `--device cpu|cuda` and `--threads`; use the same device for close comparisons because numerical rounding can change near-tied choices.

### Performance checks

Training batches next-action inference across replay transitions, in chunks bounded by `--candidate-batch-size` (default 256). Online selection and frozen-target evaluation remain separate, including terminal masks and ragged candidate sets. Board statistics use NumPy, battle context is computed once per search, and normalization constants stay on the model's device. Existing version-3/4 weight keys are unchanged. Small floating-point differences from batch-shaped CUDA kernels mean trajectories need not be bit-identical to older code.

```powershell
python -m scripts.benchmark_training --device cuda --output logs/diagnostics/target_benchmark.json
```

This creates a small synthetic replay batch, compares targets to the previous per-transition calculation, and times warmed-up calculations. It does not load saved models or replay. The local RTX 4050 sample measured about 1.8x faster target computation; that is not a whole-training speedup. Training logs placements per second (excluding validation time, including checkpoint overhead between log intervals). Keep rule and playback parity checks when changing either search backend.

New TensorBoard runs use a single event writer with hierarchical tags such as `training/loss` and `validation/median_pieces`, avoiding a writer thread and subdirectory for every metric. Existing logs remain readable in their original layout.

The Python placement search computes collision-free origins with NumPy once per piece rotation, then performs ordered BFS with duplicate paths removed at enqueue. It tracks the last significant movement directly, preserving spin eligibility, the existing depth limit, candidate ordering and movement sequences. Collision data is local to each search, so board mutations cannot leave a stale cache. The optional C++ backend below enumerates the same paths; neither backend changes model/checkpoint formats.

To profile the combined search, opponent simulation, inference and learner workload:

```powershell
python -m scripts.benchmark_pipeline --device cuda --steps 512 --output logs/diagnostics/pipeline.json
python -m scripts.benchmark_pipeline --device cuda --steps 512 --legacy-search --output logs/diagnostics/pipeline_legacy.json
python -m scripts.benchmark_pipeline --device cuda --steps 128 --profile --output logs/diagnostics/pipeline_profile.json
```

Run these sequentially with training paused for comparable timings. The benchmark defaults to observation version 5; `--observation-version 4` tests v4. It creates fresh models and a small live replay buffer, exercises mixed heuristic/random placements, and reports component times plus a deterministic game-trajectory checksum. `--legacy-search` uses the frozen test oracle. Profiling adds overhead; use runs without `--profile` for speed comparisons. These measurements exclude initialization, checkpoint I/O and periodic validation, and do not measure playing strength or guarantee the same speedup for a full training run. Existing Python training processes must be restarted from a full checkpoint to use changed search code.

To investigate replay input preparation separately, `python -m scripts.benchmark_tensor_transfers --output logs/diagnostics/transfers.json` compares the existing transfer path, CPU float conversion, non-blocking transfers and packed inputs at inference chunk sizes 128/256/512. It interleaves timing trials and checks input/target equivalence on its generated batch. `python -m scripts.benchmark_pipeline --device cuda --steps 256 --transfer nonblocking` tests the promising transfer variant in the combined workload. These options only modify the diagnostic process; production training keeps its existing tensor transfer code.

### Optional C++ placement search

Only collision checking and ordered path enumeration live in `tetris_ai/native/search.cpp`. Python still handles hold, candidate boards/features, scoring, garbage, the CNN and replay. A small `ctypes` wrapper loads the local library; no Python extension package or PyTorch rebuild is needed.

Build with an installed `clang++`/`g++`, or install a compiler into this workspace only:

```powershell
python -m pip install --target .build-tools ziglang==0.13.0
python -m scripts.build_native_search
```

The second command also accepts `--compiler <path-to-zig-or-clang++-or-g++>`. The compiler directory and compiled libraries are Git-ignored. The library filename includes a source hash, so editing the C++ source requires rebuilding. Start a new Python process after building. This build was tested on Windows x64; other platforms require their own build and validation.

Training and evaluation default to `auto`: use the matching native library if available, otherwise use Python. Force either implementation with `--search-backend python` or `--search-backend native`; an explicitly requested native library must be available. `TETRIS_SEARCH_BACKEND` sets the process default. Training records the selected backend and library path in `config.json` and prints the backend at startup. Supported standard boards/pieces use native enumeration; unsupported geometry/depth falls back to Python. Existing weights and full checkpoints work with either implementation.

```powershell
python -m scripts.benchmark_pipeline --device cuda --steps 512 --search-backend python --output logs/diagnostics/search_python.json
python -m scripts.benchmark_pipeline --device cuda --steps 512 --search-backend native --output logs/diagnostics/search_native.json
```

Run comparisons sequentially with training paused. Two local 512-placement trials per backend measured median times of 15.70 seconds for optimized Python and 12.75 seconds for C++ (about 19% less workload time). All four game-trajectory checksums matched. This excludes startup, checkpoint writes and validation, and is not a guarantee of full-run speedup. Regression tests compare candidate order, exact movement sequences and feature arrays, including spins, hold, wall positions and depth limits. Native-specific tests skip when the library is not built; run the full suite with `TETRIS_SEARCH_BACKEND=native` to exercise the native backend throughout.

## Save and resume

New runs get unique directories. `model_stepN.pth` and `model_final.pth` contain **format-version 4 recovery-trained weights by default**, or version 5 when explicitly selected. `checkpoint_latest.pt` additionally stores optimizer, target CNN, replay, both boards, pending packets, timing, candidates, RNG state, opponent snapshots, the active frozen opponent, pending metric averages and teacher state. `config.json` records the effective experiment settings.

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
