# Fast native engine (V1.1)

The current DQN weights and MCTS algorithm are unchanged. The complete 96-game
V1 reference (94 wins, 2 losses; 1896 internal Elo; 2886.9 ms mean search;
0.4405 generated APP) is the historical strength benchmark. Fast mode is a
behavior-changing engine experiment, not an automatic replacement for that
rated champion.

## Engine profiles

The shared native backend defaults to the fast profile when its rebuilt
library is available. It includes:

- Column-bitmask move generation with parallel downward closure, ordered SRS
  kicks, minimum counted lateral/rotation cost and native hard-drop-only
  reachability. No heuristic candidate pruning.
- Bounded 512-entry placement cache keyed by the complete occupied board,
  piece shape, kicks, pose, depth and movement mode; mutable paths copied on
  return. Cached shape and kick tables.
- Native batch candidate geometry, batched observation assembly and shared
  attack and projected-garbage calculations.
- Native grounded lock/clear/spin/perfect-clear geometry in normal VersusBoard
  playback; the original Python rules still compute attack and update the
  queue, scores, combo and B2B.
- Lightweight board branch copies, direct internal MCTS locks (root actions
  still replay their witness), native sampled garbage cancellation/insertion,
  SplitMix64 branch-local RNG, bounded exact-input neural evaluation caching,
  and deduplication across simultaneous frontier nodes.
- Native replay remains available for GUI predicted movement. All real-client
  movement paths, hold checks, focus checks, verified board/queue observations
  and emergency stops remain in place.

Actual match RNG and piece bag generation still use Python; the sampled
MCTS garbage RNG changes to a native stream. Public bag sampling still obeys
the known seven-bag remainder. A new seed protocol is reproducible within
the engine, not equivalent to V1's RNG stream. Tagged garbage diagnostic
boards and unsupported geometry retain Python transitions. Beam retains
its original Python branch resolution but benefits from the common movegen,
candidate and lock kernels.

The old profile is selected with `TETRIS_ENGINE=reference` or relevant
`--engine reference` flags. Explicit `TETRIS_SEARCH_BACKEND=python` runs
without native acceleration. Auto falls back if the native library is absent;
explicit native fails instead. The engine configuration and source-hashed
ABI library are recorded in MCTS evaluation and training protocols. Old
full-state training checkpoints restore the reference profile, not a new RNG
stream; new engine changes require weights-only initialization. Frozen Elo
protocols with the previous schema require a fresh output directory.

## Build and validate

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_native_search.py" -v
python -B -m unittest discover -s tests -p "test_native_exact.py" -v
python -B -m unittest discover -s tests -p "test_bitparallel_movegen.py" -v
python -B -m unittest discover -s tests -p "test_fast_engine.py" -v
python -B -m unittest discover -s tests -p "test_mcts_search.py" -v
python -B -m unittest discover -s tests -v
```

Native checks must actually run, not skip due to missing native library (ABI 5 after V1.2).
Tests compare legal placement sets, executable witnesses, common candidate
tensors, exact lock transitions, native garbage against an independent
SplitMix64 implementation, cache isolation and deterministic MCTS replay.
Do not claim actual speedup before local tests and timing.

```powershell
python -u -B -m evaluation.benchmark_movegen --positions 100 --repeats 5 --output logs/movegen-v11.json
python -u -B -m evaluation.evaluate_mcts --model best_models/opens_recovery_20000/model.pth --engine reference --methods mcts --batch-size 256 --episodes 3 --max-pieces 150 --seed 76850 --output logs/v11-reference.json
python -u -B -m evaluation.evaluate_mcts --model best_models/opens_recovery_20000/model.pth --engine fast --methods mcts --batch-size 256 --episodes 3 --max-pieces 150 --seed 76850 --output logs/v11-fast.json
```

The movegen benchmark disables the placement cache to measure the kernels.
The MCTS comparison uses identical budgets and seeds but the native RNG and
ordering can change trajectories; it is a strength/speed comparison rather
than strict parity. Compare mean/p95 decision time, APP, holes, outcomes,
expanded nodes and evaluated CNN candidates. Do not compare latency of the
new engine on weaker/shorter matches alone.

## GUI

```powershell
python -m external_clients.jstris_visual --gui --engine fast --model best_models/opens_recovery_20000/model.pth --inference-device cuda --capture-backend mss-region --debug-events-only --pause-passive-preview --search-mode adaptive --allow-soft-drop
```

This opens the existing solo-practice control panel, not an armed session.
Explicit fast mode requires the native library. Use the existing calibration,
fresh-board verification and arming workflow. The reference remains available
with `--engine reference`. No public match automation. Capture and movement
logic are not rewritten; the engine beneath them is shared.

## Remaining potential

The native kernels are not a full C++ rewrite: Python still orchestrates
MCTS, forms tensors, owns actual game queues and rules, and invokes PyTorch.
A persistent native state/tree, witness-on-demand and an AlphaZero-style
single-state policy/value network are further architectural changes. The
fast engine is a useful bridge to that design.

## V1.2 update

See [V1.2 MCTS efficiency](mcts_v12.md) for the latest ABI, optional precision and matched-state ablations. Set `TETRIS_MCTS_V12=0` and `TETRIS_MCTS_PRECISION=fp32` to use the historical V1.1 fast policy as the comparison arm.
