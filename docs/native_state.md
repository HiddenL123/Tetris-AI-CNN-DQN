# Native-state continuation of V1.3 (ABI 6)

Keep FP32, graph search, the existing Q/expansion caches, unchanged champion
weights and search budgets. No new intermediate CNN embedding cache, no
training or promotion.

## Implemented

- Sampled standard VersusBoard states store immutable uint16 rows
  (44 raw bytes for a 22x10 board), rather than nested cell lists. Hold
  branches and lightweight clones share occupancy until a lock or garbage
  insertion replaces it. Actual live, replay, rendering and training
  boards retain the list representation.
- New row-mask ABI entrypoints for bit-parallel reachability, candidate
  geometry, movement witness replay, grounded lock, garbage insertion,
  recovery features. C++ kernels consume packed rows directly. The
  native output of a hypothetical lock or garbage resolution is again
  packed rows, not a dense list. Keep original dense entrypoints.
- Exact bitwise collision tests for packed state. Graph/expansion keys
  use the existing packed bytes directly. Standard internal candidates
  share read-only contiguous board/scalar/action batch views instead of
  copying each row of the batch. The neural network still receives the
  same observation arrays and FP32 tensors.
- Native search statistics arena: contiguous vectors of node visit counts
  and edge records, referenced by stable integer IDs. C++ performs PUCT
  and discounted backups; Python keeps board/context objects, actual
  child references, transposition identity, neural frontier batching and
  orchestration. Node/edge Python wrappers use slots. The arena is scoped
  to one decision and explicitly destroyed.
- Optional unique board, public-state and sampled-state coverage counters.
  These measure successful newly simulated transitions, not only graph
  hits or generated candidates, and include terminal children. Coverage
  collection adds profiling overhead.

The defaults enable both native-state features in the fast profile.
Packed occupancy is only enabled for standard binary boards with native
exact kernels and bit-parallel move generation. Reference profile and
nonstandard board classes retain their previous compatible paths.

## Build and verify

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_native_state.py" -v
python -B -m unittest discover -s tests -p "test_mcts_v13.py" -v
python -B -m unittest discover -s tests -v
```

ABI is 6; rebuilding is mandatory. The test suite checks immutable occupancy,
clone sharing, candidate tensors, realistic playback and garbage parity,
native statistics, complete rollout budgets, search scores and coverage.
Do not count skipped native tests as passes.

Isolated Linux GCC tests of the changed functions (reconstructed bodies
matched committed source by normalized function hashes) passed packed versus
dense reachability on 80 boards, 2,945 legal witnesses checked with a scalar
traversal, 343 packed grounded locks, 300 packed garbage/RNG cases, 49,240
packed candidate geometry cases, 80 recovery-feature comparisons and 5,000
native PUCT selections/backups against independent scalar implementations.
These are isolated kernel checks, not a full repository build or Windows/CUDA
integration test. The packed replay entrypoint and end-to-end Python dispatch
are covered by the repository tests and need local verification.

## Matched-position ablation

```powershell
python -u -B -m evaluation.benchmark_native_state --positions 20 --device cuda --arms v13 packed arena native --session --output logs/mcts-native-state.json
```

All arms retain V1.3 Q cache, expansion cache, graph search, FP32, depth 7,
four roots, two scenarios and four simulations, subject to legal root count.

- v13: old list state and Python statistics (ABI 6 dense kernels).
- packed: packed occupancy and Python statistics.
- arena: list occupancy and native statistics.
- native: packed occupancy plus native statistics.

The original V1.3 arm advances the shared trajectory. Per-arm caches remain
independent. Use a new output filename if rerunning. For a separate coverage
run, add --coverage and use a new output path. The V1.3 ablation also accepts
--coverage, including the v13-no-graph comparison. Do not conflate unique
board counts, full public state counts, and sampled states.

## Controls

```powershell
# Preserve graph search, FP32, existing inference cache.
$env:TETRIS_MCTS_V13="all"
$env:TETRIS_MCTS_PRECISION="fp32"
# Disable either experimental native layer independently.
$env:TETRIS_PACKED_SEARCH="0"
$env:TETRIS_NATIVE_ARENA="0"
# Restore default fast native state.
Remove-Item Env:TETRIS_PACKED_SEARCH -ErrorAction SilentlyContinue
Remove-Item Env:TETRIS_NATIVE_ARENA -ErrorAction SilentlyContinue
```

A source-hashed ABI 6 library and both mode flags are recorded in engine
configuration; use new evaluation directories and do not silently resume
mismatched full-state checkpoints.

## Boundaries

This is not an entirely C++ simulation/search engine. Python retains battle
metadata (queue, hold, rules, timing and packet bookkeeping), allocation of
board/context wrappers and transposition DAG identity. The native arena owns
statistics rather than all game-state and neural data. Candidate tensors still
need dense arrays for the existing CNN. Persistent Q and expansion reuse is
unchanged; cross-placement visit-statistics reconciliation requires handling
newly revealed pieces, incoming garbage, sampled RNG and changed remaining
horizons. Do not blindly reuse old depth-specific visits/returns.

## ABI 7 continuation

See [full native MCTS](full_native.md). The older dense/packed/arena ABI 6 behavior remains selectable using the rebuilt ABI 7 library with `TETRIS_FULL_NATIVE=0`. The previous benchmarks explicitly disable the new coordinator for their historical arms.
