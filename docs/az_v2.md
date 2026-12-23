# V2 AlphaZero-style training cycle (ABI 9)

Authorized after the three V2 bootstrap experiments. Primary starting
weights: logs/v2-residual-scratch/model_update2000.pth. Keep the
transferred and combined models available. This is AlphaZero-inspired
policy improvement for partially observed, stochastic Tetris, NOT an
exact two-player AlphaZero game-tree solver.

## Native policy/value PUCT

The separate ABI 9 entry point uses the existing native bitboard
lock, SRS reachability, rule, attack and garbage kernels. V1's search
API is unchanged. Native tree nodes represent full observable own
board, current/held/preview pieces, remaining public bag, battle
context and prior lock metadata. Python's ragged policy/value callback
receives a batch of public nodes plus legal actions and returns
normalized priors and state values. No afterstate CNN calls.
Root legal witnesses come from the original native move-only generator;
internal paths use direct lock from native legal enumeration.
Virtual visits diversify each leaf batch. PUCT uses mean discounted
returns and a state-value first-play estimate; progressive widening
allows more actions as visits increase. Default 64 simulations,
7 placement horizon, batch 8, exploration coefficient 4, widening
6 * sqrt(visits + 1). No fixed root shortlist. No wall-clock
deadline in training. Root visits sum to completed simulations.

Each action is a stochastic transition: uniform draws without
replacement from the public remainder, refill at bag boundary,
one newly revealed piece per lock (two for empty hold), and fresh
garbage RNG. Explicit outcome links and exact public-state graph
interning share downstream evaluations. The neural callback never
receives a hidden bag tail. A combined hold+placement chooses the
placement before observing the new preview from empty hold; this
matches the existing action interface. Search imagines only the
player's moves and already pending garbage, not future opponent
attacks; actual matches include both opponents and new garbage.
Search reward is attack/cancellation shaping and -10 at topout,
discount .99, plus learned base-return value at leaf. Real targets
include +10 win/-10 loss and attack/cancellation shaping. This
one-player search approximation and opponent-blind value semantics
remain limitations, not a calibrated win-probability model.

Each seat has its own session. Retain only the actually selected
action's sampled reachable descendants, at most 512 nodes and
16 MiB estimated retained payload. Reuse only when the observed
next root matches exactly; never force a match after new garbage.
Reset visits, edge returns and root noise; reused neural evaluations
are not new simulations. Recreate session on model changes. No broad
position cache or partial CNN activation cache. Stats include
completed simulations, unique evaluated states, batches, chance
samples/outcomes, graph hits, retained evaluation reuse and elapsed
time. CPU overhead of state packing still exists; benchmark locally.

## Cycle

Frozen policy plays 6 games per iteration (default 100% equal-speed
self-play), three rule profiles. Both seats get root visits and their
actual discounted base returns. Root Dirichlet mixture .25, alpha
.15; first 25 placements per seat sample from visit counts at
temperature 1, then choose max visit count. Targets use raw normalized
visits, not temperature or prior probabilities. Finished/capped
matches follow simulator terminal semantics; caps earn no win bonus.
If the enemy has no final placement, its terminal reward is attached
to its last recorded placement. No fabricated search labels.
Per-game compressed NPZ (no pickle) stores original board and public
state, variable legal tuples, counts, selected action, observed reward,
return and seat. Manifest pins shard hashes. Replay last three
iterations, sample positions uniformly. Fresh Adam on all V2
parameters, LR 1e-6, policy CE + .5 Huber value loss, 32 states/batch,
250 updates per iteration. No model promotion or rollback. Preserve
initial and per-iteration model weights plus optimizer/RNG state.
Collection resumes at complete game boundaries, learner at completed
iteration boundaries (interrupted training repeats that iteration).
Protocol, seeds and bank identities checked; GPU bitwise determinism
not promised.

## Curriculum hooks

Default is normal self-play; do not automatically insert tactical
puzzles. Optional --recovery-fraction applies existing legal 2-4-row
garbage starts; --heuristic-fraction mixes real heuristic opponents
rather than self-play. --curriculum accepts JSON stage objects with
iteration, recovery_fraction, heuristic_fraction, profile
(mixed/balanced/combo/pressure). Fields inherit previous stage.
Example:
```json
[
  {"iteration": 3, "recovery_fraction": 0.25},
  {"iteration": 6, "recovery_fraction": 0.4, "heuristic_fraction": 0.15}
]
```
Specify the schedule before training (protocol pinned); use a new
run initialized from a saved iteration for a changed curriculum.
Further named opening/T-spin/Tetris starts and adaptive weakness
sampling remain future work; this initial cycle does not assume
hand-authored tactical solutions or private queues.

## Local build and run

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_az_search.py" -v
python -B -m unittest discover -s tests -p "test_native_full.py" -v
python -u -B -m rl.run_az train --iterations 1 --games 2 --cap 20 --depth 3 --simulations 8 --batch-leaves 4 --updates 10 --train-batch 4 --eval-games 1 --output logs/az-v2-smoke
```
Full default run after smoke passes:
```powershell
python -u -B -m rl.run_az train --output logs/az-v2-cycle1
```
Resume with identical arguments plus --resume (can extend total
--iterations). No automatic promotion, source checkpoint overwrite,
or concurrent trainer. Final weights model_iter0003.pth by default.
Baseline and per-iteration greedy development games use fixed separate
seeds and three profiles. They are not independent confirmation or Elo.
For matched greedy/search evaluation (same model and seeds):
```powershell
python -u -B -m rl.run_az evaluate --model logs/az-v2-cycle1/model_iter0003.pth --mode greedy --games 6 --output logs/az-v2-greedy
python -u -B -m rl.run_az evaluate --model logs/az-v2-cycle1/model_iter0003.pth --mode search --games 6 --output logs/az-v2-search
```
Add --opponent-model best_models/opens_recovery_20000/model.pth and
a new output directory for a fixed-seat DQN champion comparison.
Evaluation is fixed simulated speed, not live PPS or ladder Elo.
No real Windows build, native execution or CUDA training performed
in source editing environment. The integration suite must be run
locally before starting a full cycle.
