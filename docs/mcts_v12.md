# V1.2: remove redundant computation from MCTS

This is an incremental efficiency experiment on the existing DQN champion and
sampled public-bag MCTS. No model weights, observations, rewards, bag
distribution, root/scenario allocation, discount or depth are changed. The
historical V1 reference and V1.1 fast policy remain comparison arms.
V1.2 is not assigned the V1 1896 Elo rating.

## Changes

- ABI 5: native bit-parallel reachability accepts a zero path capacity to
  return only landing metadata. It skips parent/command array allocation
  and witness reconstruction. Internal hypothetical MCTS nodes use this
  mode; all root candidates, actual gameplay and viewer/GUI moves retain
  executable witnesses. Root-only on-demand reconstruction is a possible
  later refinement, not part of this change.
- Deduplication: within one hold branch, two placements with identical four
  occupied cells and the same T-spin eligibility are equivalent in our
  placement-clock simulator. Keep distinct hold branches and T-rotation
  classes even when a particular position might not score a spin.
  Internal nodes keep the first deterministic representative before
  candidate encoding/inference; at the root, evaluate the original
  candidates and select the highest-Q representative of each class.
  Root dedup is bypassed with occupied hidden cells or prior rotation.
  This frees roots for distinct placements. The existing CNN consumes
  explicit action coordinates/rotation, so equivalent geometries can have
  different Q-values; changing representatives is deliberately not
  fixed-work policy parity. If fewer than four distinct roots exist, the
  natural completed rollout count is correspondingly smaller.
- Geometry cache: immutable native placement/line-clear/stat arrays, keyed
  by complete occupied board, hidden-row count, piece geometry and sorted
  unique poses. Reuses work across future-queue scenarios with the same
  geometry. Context, attacks, future queue, hold, pending garbage and
  projected v5 features are assembled separately. Bounded 256 entries,
  restricted to standard 22x10 boards and at most 512 poses per entry.
- Optional CUDA FP16 autocast for MCTS inference, no weight conversion
  or checkpoint edits. FP32 remains the default. Neural evaluation cache
  keys include precision. Nonfinite predictions fail; FP16 is not allowed
  on CPU. FP16 can change rankings and must be measured.
- Match viewer logs candidate/inference/simulation/cache milliseconds,
  evaluated candidates, pathless candidates and geometry hits. Evaluation
  and GUI debug reports collect the same counters. Inference timing includes
  tensor creation, device transfers, network execution and host output;
  cache timing measures key construction and lookup, not every cache cost.

## Configuration

All V1.2 structural optimizations are enabled in the default fast profile
when native is available. Disable them without reverting the V1.1 kernels:

```powershell
$env:TETRIS_MCTS_V12 = "0"
$env:TETRIS_MCTS_PRECISION = "fp32"
```

Choose subsets with e.g. `$env:TETRIS_MCTS_V12="paths,geometry"`.
Restore defaults with `Remove-Item Env:TETRIS_MCTS_V12 -ErrorAction SilentlyContinue`.
`TETRIS_ENGINE=reference` disables the structural V1.2 features.
Engine configuration now records ABI, enabled features, precision and library
hash. Start new benchmark directories and weights-only training runs when
changing engine config; do not silently resume a mismatched full checkpoint.

## Build and regression checks

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_mcts_v12.py" -v
python -B -m unittest discover -s tests -p "test_fast_engine.py" -v
python -B -m unittest discover -s tests -p "test_mcts_search.py" -v
python -B -m unittest discover -s tests -v
```

The tests compare pathless metadata and normal witnesses, equivalent landing
classes including hold and T-spins, candidate features, direct transitions
versus realistic replay, cache isolation, root diversity and 32-rollout
completion. A skip due to a missing native library is not a successful native
test. Isolated C++ kernel tests are not full Windows/CUDA integration tests.

## Matched-position benchmark

```powershell
python -u -B -m evaluation.benchmark_mcts_v12 --model best_models/opens_recovery_20000/model.pth --positions 20 --device cuda --arms v11 paths dedup geometry v12 fp16 --output logs/mcts-v12-ablation.json
```

For the shorter comparison use `--arms v11 v12 fp16`. For CPU use
`--device cpu --arms v11 v12`. Defaults are depth 7, 4 roots, 2 scenarios,
4 simulations, batch 256, 1 torch thread, no deadline. The baseline selects
the actual moves used to advance the shared match. Each arm evaluates the
same board, public tracker, rules and search seed. Initial precision warmup
is not measured. Move and geometry caches are cleared per arm and position,
but retained within each search; order rotates across positions. Report
root generation and search separately, mean/median/p95, stage breakdown,
counts, action agreement and rule-equivalent action agreement. This is a
latency and decision comparison, not a strength measurement. A fresh matched
Elo panel and search-assisted head-to-head are needed to assess strength.

## Viewer and GUI

```powershell
python -m evaluation.watch_model_match --first best_models/opens_recovery_20000/model.pth --second best_models/opens_recovery_20000/model.pth --first-search mcts --second-search mcts --engine fast --search-depth 7 --root-width 4 --scenarios 2 --simulations 4 --batch-size 256 --device cuda --threads 1
```

Optional `--mcts-precision fp16` applies to both seats. The existing solo
GUI supports the same flag. No changes to calibration, focus checks, legal
movement witnesses, arming or emergency stops. No public match automation.

## Beyond V1.2

Permanent native bitboard state, piece masks, native tree storage, full
transposition graph and persistent search remain V1.3. The AlphaZero-style
single-state policy-value network remains V2.
