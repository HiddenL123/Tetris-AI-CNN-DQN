# V1.4 frozen MCTS-guided DQN

## Prior evidence

This is not the first search-guided experiment. December 2 V4 local
lookahead soft distillation (three placements, not PUCT) reduced
held-out action agreement from 51.5% to 46.1%; 99-game V4/distilled/
distilled+RL outcomes 55/40/4, 47/41/11, 47/46/6. Follow-up ranking
training improved training fit and slightly reduced held-out regret
but exact top agreement fell and its confirmation panel was skipped.
See docs/experiment_history.md and local logs/search-guided-20261202,
logs/search-preferences-20261202.

V7.2 explicitly used MCTS preference pairs alongside tactical
acquisition (35% search-driven attempts; changing student/teacher).
V1 search-assisted DDQN used MCTS behavior for 5% of nonrandom moves,
not a search target. See docs/mcts_acquisition.md and mcts_v1_release.md.
The new experiment isolates direct search supervision from RL and
tactical training, with the current frozen opens_recovery_20000 teacher.
Historical local logs and checkpoint contents have not been inspected
from the connector; the documented results are the evidence available.

## Protocol

Collection uses the existing full native ABI 8, selective graph reuse,
FP32, 7 depth / 4 roots / 2 scenarios / 4 simulations by default.
20% of positions widen to 8 roots; 75% execute the MCTS-selected action,
25% follow the teacher's greedy baseline. All positions are searched
and logged. Opponents are balanced/aggressive/defensive heuristics;
all three fixed rules profiles rotate by episode. Use real legal
playback, actual garbage and new public observations. No new
opponent actions inside imagined continuations. The teacher is frozen.
No training during collection.

5000 total positions, 4000 train / 500 validation / 500 test by default,
disjoint episode seed streams (9262200, 9362200, 9462200 onward).
Collection cut is marked separately from a terminal/capped game.
Per-game compressed NPZ shards use allow_pickle=False, independent
public-state metadata, 22x10 before board, all candidate afterstates,
raw context/actions, move witnesses, Qs, searched indices, per-scenario
scores, selected/played indices, actual immediate rewards and lock
results, and game outcomes. Actual base returns only for finished
matches. No private bag or RNG. The completed manifest pins shard hashes
and source identity. This is training data, not an in-game cache.
Collection resumes at complete episode boundaries with --resume and
identical options. Do not overwrite old banks. If interrupted, the
current unfinished game is not saved.

Training starts from identical champion weights, fresh Adam at 3e-6
or lower, 2000 updates, eight positions per update with individual
gradient accumulation. No TD updates, no target network and no
additional online self-play. This isolates the effect of search
supervision; conventional DDQN is unchanged. For each position, use
only equally searched pairs separated by >= .05 score and strictly
agreed on by all sampled scenarios. Hinge ranking margin .05, relative
Huber (gap clipped to .5, weight .25), and weak common-Q-offset anchor
(.01, not per-action retention). Half of training samples are uniform
among eligible states, half favor teacher/greedy disagreements. Both
student and teacher mask opponent summaries. No loss on unsearched
moves. Record unsearched global choices separately rather than
treat them as teacher mistakes. This does not make search estimates
unbiased or prove teacher optimality.

Report source and final on independent test split, periodically report
validation regret, pair accuracy, changed-pair accuracy, searched-only
top agreement, global shortlist coverage and conditional regret.
Preserve weight snapshots every 250 updates. No automatic best
selection or promotion. Train outputs are fresh directories, not
DDQN resume checkpoints. Training run is bounded; if interrupted,
snapshots are retained but exact optimizer resume is not implemented.
Avoid tuning on test metrics; use validation to choose a future
configuration and collect a new independent confirmation split if needed.

## Run locally

```powershell
git pull Github-DQN-CNN capture-inference-benchmark
python -B -m unittest discover -s tests -p "test_mcts_distill.py" -v
python -u -B -m curriculum.distillation.run_mcts_distill collect --positions 24 --validation 4 --test 4 --cap 8 --depth 3 --roots 4 --wide-roots 4 --scenarios 2 --simulations 2 --output logs/mcts-distill-smoke-bank
python -u -B -m curriculum.distillation.run_mcts_distill train --bank logs/mcts-distill-smoke-bank --updates 4 --report-every 2 --batch 2 --output logs/mcts-distill-smoke-train
```

Smoke may have no confident preferences with such a small bank; in
that case increase the small collection budget rather than bypass
the confidence gate. No local training was launched from the source
edit environment. Full integration tests and CUDA run are required.

```powershell
python -u -B -m curriculum.distillation.run_mcts_distill collect --output logs/mcts-distill-v14-bank
python -u -B -m curriculum.distillation.run_mcts_distill train --bank logs/mcts-distill-v14-bank --output logs/mcts-distill-v14-lr3e-6
```

Separate matched greedy panel with the existing locally stored,
hash-verified frozen CNN opponents, three rules, swapped seats, 300
piece cap. Both learner policies masked; opposing frozen CNNs retain
their normal behavior. No changes to ladder. Report wins/losses/caps/
draws, generated/sent APP, holes and actual Tetris/TSD/TST per 100.
```powershell
python -u -B -m curriculum.distillation.run_mcts_distill panel --model best_models/opens_recovery_20000/model.pth --output logs/mcts-distill-v14-panel-source
python -u -B -m curriculum.distillation.run_mcts_distill panel --model logs/mcts-distill-v14-lr3e-6/model_final.pth --output logs/mcts-distill-v14-panel-student
```

The panel is a development screen, not proof of durability. If
promising, evaluate selected checkpoint and source with independent
seeds and search-assisted evaluation. Temporary regression is not
automatic failure or rollback. Next intended experiment is a separate
AlphaZero-style policy/value transplant; reuse the same dataset's
public states and partial search scores (not equal root visits).
