# Multiplayer Tetris CNN

Train a shared CNN to choose legal placements under varied multiplayer rules and opponents. The engine has 22 rows, but the network sees only the 20 visible rows. Board-summary features also exclude hidden occupancy.

The deliverable is the trained CNN. Search supplies reachable movement sequences; the model chooses placements using the board, queue, hold, combo/back-to-back state, pending garbage, opponent summaries, timing and explicit rules. It uses one-step Double DQN with prioritized replay.

## Layout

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
