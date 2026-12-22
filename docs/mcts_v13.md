# V1.3: graph and inference reuse (first implementation stage)

Preserve the Opens Recovery 20k checkpoint, V1/V1.1/V1.2 baselines,
FP32 inference, public-bag sampling, reward and observation semantics.
No training or ladder promotion is performed. Previous matched-position
V1.2 timings were 479.9 ms and 573.9 ms in two runs, with inference the
largest stage. Timing benefits of V1.3 must be measured.

## Changes

- Individual candidate Q cache: exact board/scalar/action transport bytes
  after opponent masking, bounded to 32,768 entries. Cache misses across
  an entire synchronized frontier are deduplicated before splitting into
  GPU batches. Scatter values back to original candidate order. This can
  change floating-point batch rounding even with FP32; do not promise
  bitwise neural parity.
- Sampled-state Monte Carlo graph search: a per-decision transposition
  table interns identical child states at the same remaining horizon.
  Full hidden-inclusive packed occupancy, queue, hold, sampled bag,
  simulated garbage RNG, pending timing, rule and observation context,
  and lock/counter information are part of the exact key. No merge on
  board geometry alone. Root allocation remains fixed; outgoing edge
  counts/returns are shared at an interned node, but each incoming edge
  owns its reward and counts. Horizon decreases on every edge, so the
  graph is acyclic. At most 8,192 entries are interned. This can change
  the search policy even with the same rollout count.
- Public expansion cache: separate from full sampled-state graph keys.
  Exact public candidate context can share the ordered candidate list
  and Q array, even when sampled hidden continuations differ. Identical
  frontier expansions are coalesced before move generation. Cache up
  to 128 expansions per session, retaining only entries and Q, not
  horizon-specific visit counts or guessed continuations.
- Persistent caches in frozen-policy evaluation, the two-seat viewer,
  and solo GUI. Each seat owns its own session. Cache identity includes
  model/device/precision/engine configuration and normal parameter/buffer
  version counters; clear on changes or unknown versions. Training does
  not automatically persist these caches across weight updates. Never
  mutate frozen weights through .data or external memory while using a
  session cache.
- Native C++ piece masks: 16-bit local shape bitmap and aligned four-row
  masks for every rotation/origin. Candidate geometry uses a thread-local
  shape table; native locking uses row-wise collision and OR. Bounds,
  spins, line clears and rule semantics are unchanged.
- Reports add sample hits/misses, frontier duplicates, graph nodes/hits,
  public expansion hits/misses. Inference remains FP32 by default.

## Scope and limits

This is the first V1.3 implementation stage, not a fully native state/tree
engine. The main board objects, MCTS coordinator, child allocation and
actual piece queues remain Python. The transposition key uses packed
occupancy, not a permanently native game-state object. Full native node
pools, native board storage, and carrying actual MCTS visit statistics
across newly observed placements are not implemented. Current sampled
scenarios are regenerated at each decision; reusing old statistics without
conditioning on observed draws, garbage and remaining horizon would be
unsafe. Persistence here means reusable exact public expansions and Q
values, not rerooting a full sampled search tree.

## Controls

```powershell
# V1.2 search control, with the same rebuilt geometry kernel:
$env:TETRIS_MCTS_V13="0"
$env:TETRIS_MCTS_PRECISION="fp32"

# Restore V1.3
Remove-Item Env:TETRIS_MCTS_V13 -ErrorAction SilentlyContinue
```

Optionally set `TETRIS_MCTS_V13="qcache,graph"` or another subset of
`qcache,graph,persistent`. The default fast profile enables all three.
The native piece-mask change is exact and shared by comparison arms.
ABI is unchanged at 5, but rebuild because the source hash changed.
New protocol metadata distinguishes engine configurations. Use new
evaluation output directories.

## Build and test

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_mcts_v13.py" -v
python -B -m unittest discover -s tests -p "test_mcts_v12.py" -v
python -B -m unittest discover -s tests -v
```

Native tests must run rather than skip. Verify public-state keys,
sampled-state separation, shared-node identity, frontier dedup, exact
candidate tensors, model-version invalidation, cache bounds, legal root
witnesses and complete rollout budgets. Isolated C++ tests do not replace
Windows/CUDA integration.

## Matched-position benchmark (all FP32)

```powershell
python -u -B -m evaluation.benchmark_mcts_v13 --positions 20 --device cuda --arms v12 v13 v13-no-graph --session --output logs/mcts-v13-benchmark.json
```

Optional individual ablation:
```powershell
python -u -B -m evaluation.benchmark_mcts_v13 --positions 30 --device cuda --arms v12 qcache graph persistent v13 --session --output logs/mcts-v13-ablation.json
```

V1.2 baseline advances the shared trajectory, all arms use the same states,
seeds, rules and budget (depth 7, 4 roots, 2 scenarios, 4 simulations).
With --session, persistent arms retain their own bounded Q/expansion caches
between placements in the same episode. Without --session, all arms start
a fresh decision cache. Native geometry/movement caches clear between arms
in either case. Compare total latency, candidate count, inference batches,
sample reuse, expansion reuse, graph hits and action agreement. No FP16 arm.
Old V1.2 runner explicitly disables V1.3 search features. Benchmarks do not
establish strength; use fresh matched panel evaluation after profiling.

The existing watch_model_match and solo GUI commands use the fast profile
by default. Viewer prints graph/Q/expansion hit counts. No changes to GUI
calibration, execution guards or arming.

## Native-state continuation

See [native state](native_state.md) for ABI 6 and the packed occupancy / native statistics arena. The V1.3 benchmark explicitly disables these new features to preserve its historical comparison arms. The original live simulator and Python rules/queue orchestration remain in use.
