# Full-native MCTS (ABI 7; experimental)

The user requested remaining Python search algorithms be moved to C++.
Preserve the existing frozen champion, FP32, sampled public seven-bag,
graph search, 7-depth / 4-root / 2-scenario / 4-simulation defaults,
movement witnesses, opponent masking and attack/recovery semantics.
No new intermediate CNN-embedding caching, training or promotion.

## Implementation

The ABI 7 native engine owns the standard 22x10 sampled state, including
packed row masks, current piece, hold, preview, sampled continuation,
timing, pending packets, combo/B2B and scoring counters. It generates
and deduplicates internal moves, executes native root movement witnesses,
advances queues and hold, calculates attacks, resolves garbage, constructs
all candidate board/scalar/action observations, interns exact sampled
transposition keys, performs PUCT and discounted backups, and schedules
complete equal-budget frontier batches and root comparisons.

The existing move, geometry, candidate Q and public expansion reuse
mechanisms have native implementations. Q/expansion caches can persist
for a frozen model through the existing EvaluationCache session identity;
move/geometry reuse is scoped to the native decision. The native
transposition graph and visit counts are scoped to one decision.
No CNN intermediate caching is added. Different GPU batch shapes can
introduce ordinary FP32 rounding differences. Graph statistics and
selection are expected to match a deterministic independent evaluator;
test this rather than assume it.

The public bag sampler implements CPython integer-seeded MT19937 and
shuffle, using only the public remaining-piece set. A locally compiled
copy of public_bag.hpp had the same Git blob SHA as the committed header
and matched Python random.Random for 5,120 cases (all 128 masks across 40
seeds, 39 sampled pieces each).

For ordinary VersusBoard root enumeration, the C++ candidate encoder
also generates movement witnesses and the actual unmasked live context.
The Python dictionary adapter preserves the existing public observation
and witness API. Specialized board subclasses retain their original
root generation; the standard viewer's stripped sampled board can
still use the native search coordinator. The native root hold
enumerator never reads the private live bag.

## Boundary and status

Python remains the game/GUI and training interface, marshals public root
observations and configuration, invokes PyTorch for FP32 batches, and
formats reports. The frozen champion's combined/residual forward call
uses the contiguous native batch buffers directly. Other evaluators
use their existing batch_predict API. When a GUI guard is supplied, it
is checked through a callback during search as before. Native search
does not launch or arm any client.

Actual live BattleMatch scheduling, special/custom board algorithms,
legacy beam search and training algorithms remain outside this
standard-board MCTS migration. Cross-placement visit-statistics
rerooting is not implemented: sampled future, garbage RNG and horizons
must be reconciled before reusing such statistics. Existing expansion/Q
reuse remains intact.

The new full coordinator is opt-in pending full repository compilation,
candidate parity and Windows/CUDA integration. The isolated sampler
test is not evidence that the complete ABI 7 library builds or that
search parity/performance has been established. No full-native speedup
is claimed. The old hybrid remains default and uses the new ABI 7
library. No fallback on native MCTS errors; error messages direct the
user to the explicit hybrid control.

## Build / validate

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_native_full.py" -v
python -B -m unittest discover -s tests -p "test_native_state.py" -v
```

Rebuild required: ABI 7 and source hash includes both new headers.
Native tests must run, not skip. The full-native test checks public bag
seed parity, exact candidate and witness ordering, all v3/v4/v5 tensors,
hold, pending context, rollout scores, legal roots, coverage, private
bag independence, deadline and guard propagation. Full tests and
benchmark have not been executed on the user's checkout here.

## Benchmark (all FP32; graph retained)

```powershell
python -u -B -m evaluation.benchmark_full_native --positions 20 --device cuda --arms native full --session --output logs/mcts-full-native.json
```

- native: existing V1.3 packed board + native statistics arena with Python
  coordinator.
- full: new C++ coordinator, graph and existing caching enabled.

Both use the same observed baseline trajectory, public scenarios and
fixed rollout budget. Optional coverage-only ablation:

```powershell
python -u -B -m evaluation.benchmark_full_native --positions 30 --device cuda --arms native full full-no-graph hybrid-no-graph --session --coverage --output logs/mcts-full-native-coverage.json
```

Compare latency, median/tail, action/landing agreement, completed
rollouts, Q evaluations, inference batches, unique state counts and
search scores. With --coverage, extra instrumentation adds overhead.
Use separate filenames for repeat runs.

## Opt in after local validation

```powershell
$env:TETRIS_FULL_NATIVE="1"
$env:TETRIS_MCTS_V13="all"
$env:TETRIS_MCTS_PRECISION="fp32"
```

Run the normal viewer or evaluator command. Full mode requires standard
22x10 VersusBoard with standard shapes/kicks, FP32, exact bit-parallel
kernels and the V1.3 Q and expansion caches. This is not an unsupported
custom board backend. Return to hybrid with:

```powershell
$env:TETRIS_FULL_NATIVE="0"
```

Protocol metadata includes full_native and ABI 7. Keep new evaluation
outputs separate and do not resume incompatible full-state checkpoints.

## ABI 8 continuation

The full-native backend now has optional selective cross-placement graph retention; see [rerooting](reroot.md). The existing full-native benchmark arms disable rerooting to preserve their comparison. Rebuild ABI 8 before running either backend.
