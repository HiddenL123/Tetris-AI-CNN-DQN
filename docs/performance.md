# Performance and native search

[Back to the project README](../README.md). Run commands from the repository root.

## Profiling and benchmarks

### Simulator timing after package consolidation

An alternating CPU comparison against `cb3d29e3` measured 3.44 ms per
turn before and 2.98 ms after the simulator changes, a 13% reduction in
median time. Each run used three 45-turn native-engine matches with the
balanced heuristic selecting player moves and realistic movement replay.
One warm-up pair preceded eight measured pairs. Timing included a serialized
state check after each turn. The comparison covers simulator overhead only.
CNN inference and MCTS were outside this measurement.

| Seed | Rules | Opponent | Observation version | Recovery weight |
| --- | --- | --- | ---: | ---: |
| 1326 | balanced | balanced | 4 | 0 |
| 1327 | pressure | aggressive | 5 | 1 |
| 1328 | combo | defensive | 4 | 0.6 |

All three matches started with recovery probability 1. The paired runs
matched on move sequences, actions, rewards, board state and RNG. A separate
comparison of 180 dense and packed positions across versions 3–5 matched
all 23,076 candidate paths and observation tensors. The simulator now finds
opponent height from the first occupied visible row, reuses the post-lock
health measurement, and fills shared non-clear features once per batch.

Training batches next-action inference across replay transitions, in chunks bounded by `--candidate-batch-size` (default 256). Online selection and frozen-target evaluation remain separate, including terminal masks and ragged candidate sets. Board statistics use NumPy, battle context is computed once per search, and normalization constants stay on the model's device. Existing version-3/4 weight keys are unchanged. Small floating-point differences from batch-shaped CUDA kernels mean trajectories need not be bit-identical to older code.

```powershell
python -m tools.diagnostics.benchmark_training --device cuda --output logs/diagnostics/target_benchmark.json
```

This creates a small synthetic replay batch, compares targets to the previous per-transition calculation, and times warmed-up calculations. It does not load saved models or replay. The local RTX 4050 sample measured about 1.8x faster target computation; that is not a whole-training speedup. Training logs placements per second (excluding validation time, including checkpoint overhead between log intervals). Keep rule and playback parity checks when changing either search backend.

New TensorBoard runs use a single event writer with hierarchical tags such as `training/loss` and `validation/median_pieces`, avoiding a writer thread and subdirectory for every metric. Existing logs remain readable in their original layout.

The Python placement search computes collision-free origins with NumPy once per piece rotation, then performs ordered BFS with duplicate paths removed at enqueue. It tracks the last significant movement directly, preserving spin eligibility, the existing depth limit, candidate ordering and movement sequences. Collision data is local to each search, so board mutations cannot leave a stale cache. The optional C++ backend below enumerates the same paths; neither backend changes model/checkpoint formats.

To profile the combined search, opponent simulation, inference and learner workload:

```powershell
python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 512 --output logs/diagnostics/pipeline.json
python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 512 --legacy-search --output logs/diagnostics/pipeline_legacy.json
python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 128 --profile --output logs/diagnostics/pipeline_profile.json
```

Run these sequentially with training paused for comparable timings. The benchmark defaults to observation version 5; `--observation-version 4` tests v4. It creates fresh models and a small live replay buffer, exercises mixed heuristic/random placements, and reports component times plus a deterministic game-trajectory checksum. `--legacy-search` uses the frozen test oracle. Profiling adds overhead; use runs without `--profile` for speed comparisons. These measurements exclude initialization, checkpoint I/O and periodic validation, and do not measure playing strength or guarantee the same speedup for a full training run. Existing Python training processes must be restarted from a full checkpoint to use changed search code.

To investigate replay input preparation separately, `python -m tools.diagnostics.benchmark_tensor_transfers --output logs/diagnostics/transfers.json` compares the existing transfer path, CPU float conversion, non-blocking transfers and packed inputs at inference chunk sizes 128/256/512. It interleaves timing trials and checks input/target equivalence on its generated batch. `python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 256 --transfer nonblocking` tests the promising transfer variant in the combined workload. These options only modify the diagnostic process; production training keeps its existing tensor transfer code.

## Optional C++ placement search

Only collision checking and ordered path enumeration live in `tetris_ai/native/search.cpp`. Python still handles hold, candidate boards/features, scoring, garbage, the CNN and replay. A small `ctypes` wrapper loads the local library; no Python extension package or PyTorch rebuild is needed.

Build with an installed `clang++`/`g++`, or install a compiler into this workspace only:

```powershell
python -m pip install --target .build-tools ziglang==0.13.0
python -m tools.build.build_native_search
```

The second command also accepts `--compiler <path-to-zig-or-clang++-or-g++>`. The compiler directory and compiled libraries are Git-ignored. The library filename includes a source hash, so editing the C++ source requires rebuilding. Start a new Python process after building. This build was tested on Windows x64; other platforms require their own build and validation.

Training and evaluation default to `auto`: use the matching native library if available, otherwise use Python. Force either implementation with `--search-backend python` or `--search-backend native`; an explicitly requested native library must be available. `TETRIS_SEARCH_BACKEND` sets the process default. Training records the selected backend and library path in `config.json` and prints the backend at startup. Supported standard boards/pieces use native enumeration; unsupported geometry/depth falls back to Python. Existing weights and full checkpoints work with either implementation.

```powershell
python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 512 --search-backend python --output logs/diagnostics/search_python.json
python -m tools.diagnostics.benchmark_pipeline --device cuda --steps 512 --search-backend native --output logs/diagnostics/search_native.json
```

Run comparisons sequentially with training paused. Two local 512-placement trials per backend measured median times of 15.70 seconds for optimized Python and 12.75 seconds for C++ (about 19% less workload time). All four game-trajectory checksums matched. This excludes startup, checkpoint writes and validation, and is not a guarantee of full-run speedup. Regression tests compare candidate order, exact movement sequences and feature arrays, including spins, hold, wall positions and depth limits. Native-specific tests skip when the library is not built; run the full suite with `TETRIS_SEARCH_BACKEND=native` to exercise the native backend throughout.

