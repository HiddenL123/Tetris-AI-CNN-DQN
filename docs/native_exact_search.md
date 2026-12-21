# Exact native search optimization (V1.1 candidate)

Scope: frozen champion, identical fixed search budget and ordering. No training,
model changes, reward changes, altered rollout policies, or new random streams.

## Implemented

- Native batch geometry converts the binary board to ten-bit rows once per
  current/held-piece placement enumeration. Compute placed/line-cleared boards,
  visible holes, column bumpiness, and total height for every candidate in C++.
  Keep original action ordering and movement sequences. Python owns T-spin
  classification, attack tables, projected context, and CNN input layout.
- Native movement replay follows each existing command and first-successful
  SRS kick. Last-move semantics, landing position, O-piece handling and hard
  drops are preserved. Python still owns locking, hold/queue advancement,
  scoring, garbage insertion and Python RNG. Unsupported or invalid paths
  fall back to original replay.
- Native ABI 2; source-hashed library requires rebuild. Existing C++ enumeration
  is unchanged. Exact kernels disabled by default.
- Python RNG intentionally retained: a C++ std::mt19937 with the same integer
  seed is NOT Python random.Random. Porting its state and bit consumption
  exactly would be a separate measured optimization.

## Build and check

```powershell
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_native_search.py" -v
python -B -m unittest discover -s tests -p "test_native_exact.py" -v
python -B -m unittest discover -s tests -p "test_mcts_search.py" -v
python -B -m unittest discover -s tests -v
```

Native tests must actually run (not skip because the library is missing).

```powershell
python -u -B -m evaluation.compare_native_mcts --max-pieces 10
```

This compares exact candidate tensors, legal action order, movement paths,
selected index, per-root scores and rollout details, expansions, and full
actual match transitions including RNG state. Both arms use the same native
enumerator, model, seeds, profiles and batch grouping. Defaults are 30 positions
at most (10 per profile), depth 7, 4 roots, 2 scenarios, 4 simulations per
root/scenario = 32 rollouts, batch 256. Timing alternates the arm order, excludes
the first pair from the aggregate and includes root candidate generation.
Any mismatch stops the run and leaves a JSON record of the position. If the
GPU introduces floating-point nondeterminism, investigate rather than silently
relaxing exact comparison; CPU is available to isolate this.

Do not claim universal equivalence from a finite test. Do not enable by default
until tests and real-model parity pass. Compare actual latency, not only kernel
microbenchmarks. No timing improvement is assumed.

## Use after parity passes

```powershell
python -u -B -m evaluation.evaluate_mcts --model best_models/opens_recovery_20000/model.pth --methods mcts --batch-size 256 --exact-native --episodes 2 --max-pieces 50 --output logs/champion-native-exact.json
```

For other runners, including the GUI, the explicit environment flag enables
the new kernels when the native backend is selected:

```powershell
$env:TETRIS_SEARCH_BACKEND = "native"
$env:TETRIS_EXACT_NATIVE = "1"
# Launch the existing permitted solo/evaluation command.
Remove-Item Env:TETRIS_EXACT_NATIVE
```

A fixed wall-clock budget can produce different choices even when the kernels
are exact, because more rounds may finish. Compare equal rollouts first.

## Further optimizations that should preserve fixed-work results

- Cache geometry and immutable shape/kick tables by exact inputs.
- Reuse per-candidate CNN results with verified identical input, model weights
  and numerical behavior; retain inference grouping if exact floating-point
  equality is required.
- Compact native lock state and exact garbage resolution with parity tests
  including Python RNG state; eliminate expensive object copying.
- Store a native transposition cache for deterministic transition or geometry
  data (not shared PUCT statistics). Exact state keys must cover all relevant
  board/context, queue, hold, rules and garbage information.
- Incremental features and native tree bookkeeping with identical ordering,
  tie breaks, arithmetic, and backup order.

## Separate behavior-changing experiments

- Persistent subtree visit/value reuse across actual placements (new horizon,
  information and sampled scenarios).
- Root-level PUCT, successive halving, different progressive widening, or
  reallocating rollouts to stronger roots.
- Iterative deepening, time budgets, changing depth/breadth, leaf bootstraps
  or early branch termination.
- Chance-node/information-set MCTS rather than optimistic independent scenarios.
- Hybrid lightweight evaluator, learned policy priors, precision reduction,
  pruning or distillation of the CNN.
- Faster non-Python-compatible RNG, or different scenario sampling.
- Sharing statistics across transpositions instead of just deterministic data.

These require matched strength-vs-compute evaluation, not merely parity.
