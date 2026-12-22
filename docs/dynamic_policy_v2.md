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

## Single-residual V2 variants

The original combined policy/value model remains the reference.
The new `dynamic_residual_policy_value_v2` model removes the classic
branch entirely. It retains the residual source's stem, three FiLM
blocks, one-hot projection, context and visible readout; expands
the spatial trunk to all 22 rows; adds two identity-initialized
FiLM residual blocks (dilations 1 and 2); and adds a shape encoder
and ordered preview self-attention. The piece-mask adapter and
attention output start at zero so the inherited context is not
abruptly replaced. Shape embeddings are computed for the 28 standard
piece/rotation combinations once per forward. They augment IDs, not
replace them. Four cell features, rotated shape embedding, immediate
completed rows, row fill and contact fractions inform the shared
action MLP. All these geometry features are vectorized, without
constructing a dense post-placement board per candidate. Exact
post-clear holes, garbage cancellation/attack and more elaborate
deterministic descriptors are deferred rather than approximate
engine rules in the policy head. Reflection, public input semantics,
legal witnesses, ragged batching, FP32 and training targets are the
same across the variants.

- `combined`: original two-backbone transfer reference (default
  for compatibility with existing commands/checkpoints).
- `residual-transfer`: the new single backbone with pretrained
  compatible residual weights, 500 frozen inherited updates, then
  inherited LR 1e-6; newly initialized layers LR 1e-4 throughout.
- `residual-scratch`: identical single residual architecture, no
  inherited weights; all parameters use head LR 1e-4 from step one.
  The scratch and transfer variants have identical newly initialized
  layer weights at a fixed seed. This is a comparison of practical
  bootstrap schedules, NOT a pure causal comparison of initialization
  alone (learning rates and freezing differ).

Same source bank, split, sampling seed, 2000 updates, batch 32,
objective, target temperatures, reflection and evaluation controls.
The runner prints actual parameter totals and inherited count.
Both residual variants have the same checkpoint architecture tag;
provenance identifies the variant. The existing V2 loader,
benchmark, and greedy pilot support both; V1 DQN remains unchanged.

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -B -m unittest discover -s tests -p "test_dynamic_policy.py" -v
python -u -B -m curriculum.distillation.run_dynamic_policy train --variant residual-transfer --updates 8 --warmup 4 --batch 4 --report-every 4 --output logs/v2-residual-smoke
python -u -B -m curriculum.distillation.run_dynamic_policy train --variant residual-transfer --output logs/v2-residual-transfer
python -u -B -m curriculum.distillation.run_dynamic_policy train --variant residual-scratch --output logs/v2-residual-scratch
python -u -B -m curriculum.distillation.run_dynamic_policy train --variant combined --output logs/v2-combined-reference
```

If the combined reference has already been trained on the identical
protocol, reuse its results instead of repeating it. Compare
history.json (validation) and test.json (held-out) and matched greedy
benchmark/pilot on each model_final.pth, with separate output
directories. Do not select on repeated held-out test results;
reserve independent gameplay seeds for later confirmation.
No automatic promotion or V2 search/self-play launch.

Validation during source edit: exact residual_policy.py blob tested with CPU PyTorch 2.10, a shape-compatible synthetic source trunk and stub geometry/API modules. Width 8 and champion-shaped width 64 both passed forward/backward, single-vs-batch, zero-action value and deterministic line/contact checks. The width64 synthetic configuration has 1,389,534 parameters. This is not a full-repository test, real checkpoint load, native legality test or CUDA bootstrap. Run the local commands above.
