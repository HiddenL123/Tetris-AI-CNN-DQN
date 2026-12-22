# V2 preliminary dynamic policy/value network

Separate from V1 DQN. The current champion remains protected.

## Action space and reflection

Native bitparallel enumeration generates exact reachable landing
tuples (origin x/y, rotation, hold, last movement class) and their
movement witnesses. The hold branch sees the known preview only; its
placeholder tail does not affect legality. No candidate afterstate
observation generation, fixed 5,280-output grid, or action geometry
deduplication. For each legal action encode 17 numeric features:
origin x/y, rotation one-hot, hold, last class one-hot, placed piece
one-hot; additionally gather the four occupied cell feature vectors.
The result list is variable length, and its order always corresponds
to the original native witness list. The model scores legal moves
only; no illegal logits or padding. Ragged batches concatenate moves
and use an owning-state index. Static geometry tables are precomputed.

Default reflection canonicalization compares board occupancy and
public piece/pose state lexicographically against their horizontal
reflection. Swap L/J and S/Z; preserve I/T/O; mirror rotations and
SRS origins from occupied-cell geometry, including negative origins.
Reflect the current pose, queue, hold, public remaining bag and every
action together, preserving action order. No reflection of actual
move generation, game rules or actual execution. This is a representation
symmetry bias, not proof of mirror-symmetric reachability under SRS
kicks/spawn. No mirror-transformed witness execution. Disable with
--no-reflection in a separate matched bootstrap; no measured benefit
yet. No new general position cache. Existing native bounded
move generation cache is unchanged.

## Model surgery

Both existing champion CNNs and their learned projections/context
blocks retained; classic first value representation retained, old
candidate Q/action heads removed. Both trunks execute once per
pre-move state. Board input includes 22 rows: inherited convolutions
consume 20 visible rows, new state/feature adapters include hidden
rows, pose, bag and pending garbage information. Context and scalar
semantics necessarily change; weight transfer is not behavioral
equivalence. Current support is standard tetrominoes, v4 one-hot
combined_pruned_v1 source only. New local feature projection gathers
four occupied cells per move, combines them with global features and
the action descriptor, and applies a shared small MLP. Value depends
only on state, not action order or count. FP32 throughout.

## Bootstrap, not AlphaZero self-play

Existing V1.4 bank (hash verified, separate whole-game splits).
Start with all-action teacher softmax Q probabilities. On the searched
subset, interpolate the conditional distribution toward softmax of
MCTS scores, keeping the subset's total probability mass; unsearched
moves retain their original probability. Equal root visits are NOT
an AlphaZero target. Approximate scalar value uses maximum teacher
search base-return score and Huber loss, not a calibrated win
probability. Policy cross-entropy + 0.5 value loss. Fresh Adam,
32 states per step, 2000 updates, 500 frozen-backbone steps,
1e-6 inherited parameters and 1e-4 new parameters. No changes to
production DDQN. Periodic snapshots plus optimizer/RNG checkpoint;
resume with identical options and --resume, not exact bitwise
guaranteed across nondeterministic devices. Final held-out test,
validation regret, coverage, teacher agreement and value error.
Separate new output directories; no promotion.

## Commands

From repository root, with previously built ABI 8:

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -B -m unittest discover -s tests -p "test_dynamic_policy.py" -v
python -u -B -m curriculum.distillation.run_dynamic_policy train --updates 8 --warmup 4 --batch 4 --report-every 4 --output logs/v2-dynamic-smoke
python -u -B -m curriculum.distillation.run_dynamic_policy train --output logs/v2-dynamic-bootstrap
```

Use --bank if V1.4 bank is elsewhere. To resume, use identical
arguments plus --resume. To test noncanonical encoding, use
--no-reflection and a new output directory.

```powershell
python -u -B -m curriculum.distillation.run_dynamic_policy benchmark --model logs/v2-dynamic-bootstrap/model_final.pth --positions 30 --output logs/v2-dynamic-speed
python -u -B -m curriculum.distillation.run_dynamic_policy pilot --model logs/v2-dynamic-bootstrap/model_final.pth --output logs/v2-dynamic-pilot
```

Benchmark compares greedy V1 and V2 on identical public states with
GPU synchronization, legal-action set equality check and rotating
order; not a comparison of playing strength or MCTS latency.
Pilot is single-seat greedy vs heuristics only, a smoke test, not Elo.
Old DQN viewer/loader and full native MCTS callback do NOT accept V2
policy/value checkpoint. Native policy-guided PUCT, chance handling,
graph rerooting and self-play with visit targets are next integration
steps. Do not feed V2 policy logits to the old Q planner. No Windows
build/training or repository unittest run was performed by this
source edit; run local tests before committing to longer training.
