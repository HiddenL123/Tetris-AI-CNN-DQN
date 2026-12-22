# Selective native graph rerooting (ABI 8, experimental)

Preserve FP32, graph search, public-bag sampling, the champion and the
existing rollout budget. No intermediate CNN cache or broad position
database. Opening-book work is deferred separately.

## How the graph is reused

1. After a completed search, retain the reachable successor subgraph
   under the selected root action, across its sampled scenarios.
   Discard the other branches. Bound retention to 512 nodes and a
   16 MiB conservative estimated node/expansion payload budget. This is
   not a bound on total process memory or the current search's workspace.
2. At the next placement, match the newly observed board, current piece,
   entire preview, hold, pose/last move, combo/B2B, pending packet amounts
   and due times, clock/rate, rules/observation configuration and last
   clear/attack/spin. Require clear hidden rows (the standard public
   search masks hidden occupancy). Drop the graph if there is no match.
   V3/V4 next-lock clock is not an input and is normalized only in
   reroot mode; V5 must match it exactly.
3. Index only descendants of the matching successor roots. Use exact
   neural-input keys to seed the new root Q evaluation, preserving its
   live legal witnesses and full candidate ordering. Graft a retained
   complete expansion when an internal node matches the public context.
   Candidate afterstates do not depend on the unseen continuation.
4. Draw new public seven-bag scenarios normally. Never substitute old
   guessed pieces for new observations or reuse the live private bag.
   A retained internal transition may be copied only when the action,
   full public context, relevant first one/two draws and last lock
   metadata agree; if garbage was received, sampled RNG must match too.
   Rebase the successor's unused bag, RNG and cumulative counters to
   the new scenario. Otherwise simulate it normally. Always replay
   the new root action's legal witness.
5. Old edge visit counts/discounted returns can seed PUCT only with
   identical remaining horizon, matching relevant sampled continuation
   (conservative 2*remaining+2 draws), and matching RNG if pending
   garbage exists. Store this evidence separately from fresh counts;
   do not recursively retain inherited visits. The new root scores
   always use fresh complete rollout returns. At fixed depth 7, the
   retained nodes have shifted one level, so old visits normally do
   not transfer: expansions and compatible transitions can still be
   reused. This is deliberate, not blind reuse of shorter-horizon values.

The previous selected reachable graph is the only cross-placement
position store. Existing bounded Q/expansion LRUs continue to deduplicate
repeated inputs within the current search; in selective mode they clear
between decisions and on early exits. No disk cache, no unbounded
accumulation, no claim of exact GPU bitwise parity. Cache/session
invalidation on normal weight/model/device/config changes remains.

For live multiplayer, newly received garbage, different lock timing,
or an unpredicted preview can make exact matches rare. Measure the hit
rate instead of assuming a large speedup. Fresh scenarios are never
biased toward previous guesses just to increase the hit rate.

## Build and test

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_native_full.py" -v
python -B -m unittest discover -s tests -p "test_native_reroot.py" -v
```

ABI 8 changes Config and Stats; rebuild required. Regression tests exercise
a controlled matching successor, fresh scenario comparison, garbage
invalidation, model change invalidation and retained memory limits.
These tests have been added, not executed in the repository here. The
working environment cannot fetch the repository directly for compilation.
Do not claim validation until the native suite actually runs, not skips.

## Benchmark

```powershell
python -u -B -m evaluation.benchmark_reroot --positions 30 --device cuda --arms full reroot decision --session --output logs/mcts-reroot.json
```

All arms use native C++, FP32, graph search and the same depth/rollout
budget:
- full: existing ABI-7-style bounded Q/expansion session cache, no graph
  retention.
- reroot: selective retention described above.
- decision: Q/expansion reuse scoped to each decision, no session state.

The matched-state benchmark follows the reroot arm's selected actions by
default so its retained graph is tested against the actual next observed
state. Choose `--follow-arm full` if the original baseline trajectory is
desired instead. All arms use the same freshly sampled scenario seeds
and observed states. Session caches are independent and reset at episode
boundaries. Use a new output filename when repeating a run. Add
`--coverage` only for a separate coverage test, since it adds overhead.

New counters per decision:
- reroot_matches: old sampled successor roots exactly matching the observation.
- reroot_nodes: new graph nodes grafting a complete retained expansion.
- reroot_inputs: candidate rows in grafted expansions (not necessarily net
  saved CNN calls; some would have been reused within the decision anyway).
- reroot_q_hits: exact Q hits on keys seeded from the matched old root.
- reroot_edges: compatible previously simulated internal transitions copied.
- reroot_visits: inherited exact-horizon visits used as PUCT priors.
- retained_nodes/retained_bytes: bounded next-decision graph payload.

Compare end-to-end latency, evaluated_candidates, prediction batches,
match rates, action agreement and completed rollouts. Actual strength at
equal time budget still requires a separate panel evaluation.

## Enable after tests

```powershell
$env:TETRIS_FULL_NATIVE="1"
$env:TETRIS_REROOT="1"
$env:TETRIS_MCTS_V13="all"
$env:TETRIS_MCTS_PRECISION="fp32"
```

Use the existing viewer/evaluator commands. Reroot needs a session
EvaluationCache per seat/episode (already supplied by these callers);
training code without a session retains nothing across placements.
Return to the existing full-native mode with
`$env:TETRIS_REROOT="0"`. Reroot is opt-in pending local validation.
Engine metadata records the mode and ABI.

## Opening book (separate future work)

Restrict to validated early-game plans, keyed by the known piece order,
hold, board/garbage context, rules and model/checkpoint identity.
Do not assume an empty board alone determines an opening. Cap the
book by early-game depth, entries and memory; validate legality and
use normal search on misses or when garbage invalidates a plan.
