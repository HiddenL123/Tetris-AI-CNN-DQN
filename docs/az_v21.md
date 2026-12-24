# V2.1 ranked AlphaZero PBT

Separate, opt-in successor to the stabilized V2 run. The existing DDQN,
original V2 trainer, stability branch, V2 architecture, and ABI 9 native
engine are preserved. No native recompilation is required for these
Python-only changes if the installed ABI 9 library already works. No
local GPU training or archive promotion is launched by the source edit.

## Protocol

- Six sequential GPU learners, warm-start from the same explicitly
  selected V2 weights. Fresh Adam at 3e-7, 1e-6 and 3e-6 (two seeded
  learners each), 50 updates per six-game collection, five collections
  per round, eight rounds by default. Continuing learners retain Adam.
- Freeze the best competitive archive member as the battle teacher for
  the whole round. A separate tactical archive can generate curriculum
  search. Candidate learners do not become teachers mid-round.
- Requested training-opponent mix: 30% archived DQN, 25% previous
  population, 20% historical V2, 15% heuristics, 10% equal-model
  self-play (both seats recorded). Empty categories explicitly fall
  back to heuristics; the first round has no prior population.
  Other V2 opponents play greedily; only searched teacher seats
  generate labels. Every match uses equal simulated PPS. CNN opponents
  retain normal observations by default; --blind-cnn is a diagnostic.
- Maintain independent, immutable replay shards (last ten collection
  batches per lineage), original actual discounted returns, seven-lock
  windows preceding successful Tetrises/full T-spins from high-APP
  games, and real 2–4-row garbage recovery starts. Within the battle
  share, sample 20% offensive windows, 15% recovery, 65% normal.
  Missing strata fall back to available battle replay, reported.
  Historical policy anchors default to 25% of the entire batch;
  tactical policy-only share is opt-in. Neither receives a fabricated
  multiplayer value label. No routine rollback.
- Rank on matched frozen heuristic/CNN/V2 panel (same profiles,
  seeds, both actual seat assignments); wins, fewer losses, sent APP
  as in DQN PBT. Protect top three distinct weight-file hashes across
  rounds. Default bottom two inherit top two current learners' exact
  saved weights, Adam moments and replay references, retaining the
  recipient LR. Middle and top learners continue. Optional
  --allocation ranked321 gives the historical protected-archive
  3/2/1 allocation with donor rate plus alternatives. No automatic
  promotion into best_models or the existing official Elo ladder.
- Independent confirmation seeds, longer caps, optional confirmation-
  only CNN and V2 opponents, and separate V2 ladder/round robin.
  Same selection seeds are a development screen, not a confidence
  guarantee; caps are not wins. No old Elo ratings are directly
  comparable without a matched protocol.
- Save model and optimizer at each slot-round boundary; population.json
  is the committed round boundary. A resume repeats an interrupted
  round in a new attempt directory, retaining all partial artifacts.
  It does not recover an unfinished game's or slot's exact RNG state.
  Seeds are deterministically derived from round, slot and collection;
  CUDA bitwise determinism is not promised. Only --rounds may be
  extended on resume (plus --resume). Do not move/delete referenced
  checkpoints or replay shards; donor copies share immutable paths.

## Search quality and value

The frozen panel supports greedy, deterministic PUCT, exploration,
simulation/depth/PUCT ablations, and network/heuristic/zero leaf values.
Heuristic leaf is a simple negative hole/height/bumpiness diagnostic,
not a validated stronger teacher. The value calibration tool fits a
positive affine transform on whole games and audits on distinct games.
Apply --value-scale/--value-bias only after confirming improvement
in matched search games. It is not a win-probability model. A fit on
one checkpoint may become stale as the learner changes.

Default training preserves the existing V2 actual base returns.
--value-target-mode dqn-shaped is a controlled alternative using the
original DQN recoverability potential. With terminal potential zero,
the shaped complete-episode return is base return minus initial
potential; the search callback converts shaped network values back
to base space before the unchanged native backups. Existing base
checkpoints are compatible. Do not train shaped checkpoints in the
old V2 trainer. Do not mix this ablation with other changes when
estimating its effect. Separate outcome/value heads, actual future
opponent simulation, adaptive compute and deployment optimization
remain later architecture/search work.

## Tactical curriculum

Reuse the trusted local V6 bank's positive train roots, including
TSD, TST, donations, lifted/perturbed cases, first-bag opening
construction where available. Add certified Tetris L1/L2 roots using
the old V3 generator (75% construction). Do not use untrusted pickle
banks. No fixed demonstration action labels: compare a legal MCTS
trajectory to the certified reference's actual generated attack and
APP on the same publicly sampled continuation and require safe board
health. The reference path is replayed only to obtain scalar
reference results; the network sees legal actions and search visits.
Allow up to two extra placements by default, subject to APP tolerance
and a seven-piece cap. Named move frequency is reported separately;
an equally productive safe alternative is valid.

Natural or synthetic roots whose public current+preview sequence has
an unknown bag phase are sampled conditional on compatible phases.
Known first-bag openings use phase zero. Never read the original
hidden tail for search; replace it with a public-consistent sample.
If no legal phase exists or the certified reference is not reachable
on that sample, explicitly report ineligible; do not invent labels.
Solo tactical rollouts retain current pending garbage but no future
opponent attacks. This is not the original DQN live puzzle evaluation
protocol and cannot establish natural skill transfer on its own.

Family-balanced train sampling adapts from prior train-only discovery
success. Validation is separate, fixed-seed, greedy, macro-averaged
by family. Tactical acquisition can rank by skill success instead of
competitive rank, while competitive champion remains protected.
--acquisition-rounds N selects the first N rounds by tactics, then
competitive recovery, optionally keeping --recovery-tactical-fraction
of previously successful policy targets. --recovery-refresh collects
additional tactical targets during recovery. Set recovery fraction to
zero for a no-retention control. The dedicated tactical archive is
preserved and independently evaluated. For external confirmation
use --tactical-confirm-bank and --tactical-confirm-split on a truly
independent bank; some older advanced banks contain only train and
validation and lack test roots. Exact manifest key overlap is rejected;
mirror/geometry leakage beyond those keys must still be audited.
No forced promotion or automatic next experiment.

## Windows local commands

First fetch the branch and run the tests:
```powershell
git fetch Github-DQN-CNN
git switch -c az-v21-ranked-pbt --track Github-DQN-CNN/az-v21-ranked-pbt
python -B -m unittest discover -s tests -p "test_az_search.py" -v
python -B -m unittest discover -s tests -p "test_az_v21.py" -v
$model = "logs/az-v2-stabilized01/model_iter0009.pth"
Test-Path $model
```

Smoke (small game caps; no local archived opponents or tactical bank):
```powershell
python -u -B -m rl.pbt.run_az_ranked_pbt --source $model --rounds 1 --collections 1 --games 2 --updates 2 --train-batch 4 --cap 8 --eval-cap 8 --confirm-cap 8 --confirm-episodes 1 --depth 2 --simulations 4 --batch-leaves 2 --heuristics-only --anchor-fraction 0 --output logs/az-v21-smoke
```

Frozen matched search baseline (36 games per arm with heuristics only,
two seeds x three styles x three profiles x two seats):
```powershell
python -u -B -m evaluation.evaluate_az_panel --model $model --mode greedy --heuristics-only --output logs/az-v21-greedy
foreach ($s in @(16,64,128)) {
    python -u -B -m evaluation.evaluate_az_panel --model $model --mode search --simulations $s --heuristics-only --output "logs/az-v21-search-$s"
}
python -u -B -m evaluation.evaluate_az_panel --model $model --mode explore --simulations 64 --noise 0.25 --explore-pieces 25 --heuristics-only --output logs/az-v21-explore64
python -u -B -m evaluation.evaluate_az_panel --model $model --mode search --value-mode heuristic --heuristics-only --output logs/az-v21-heuristic-leaf
python -u -B -m evaluation.evaluate_az_panel --model $model --mode search --value-mode zero --heuristics-only --output logs/az-v21-zero-leaf
python -u -B -m evaluation.calibrate_az_value --model $model --heuristics-only --output logs/az-v21-value-calibration
```
Use identical seed/cap/opponents when comparing, and choose a search
configuration only after evidence. Add the full historical panel by
omitting --heuristics-only. It requires local best_models manifests.
The earlier benchmark did not yet establish teacher superiority.

Initial two-round PBT screen (competitive; matched LR comparison):
```powershell
python -u -B -m rl.pbt.run_az_ranked_pbt --source $model --rounds 2 --screen-rounds 2 --simulations 64 --output logs/az-v21-lr-screen
```
Replace 64 by the validated search budget. This is 3,000 attempted
updates across six slots before any donor replacement; it is not
equivalent to one model trained 3,000 updates. Full eight-round
defaults are substantially larger. Use a fresh directory per ablation.

Curriculum acquisition and competitive recovery (substitute the actual
local V6 bank directory and independently held-out bank when available):
```powershell
$bank = "datasets/YOUR_CERTIFIED_V6_BANK"
python -u -B -m curriculum.acquisition.run_az_curriculum --model $model --bank $bank --split validation --tactical-roots 32 --output logs/az-v21-tactical-search
python -u -B -m rl.pbt.run_az_ranked_pbt --source $model --tactical-bank $bank --rounds 8 --acquisition-rounds 3 --tactical-fraction 0.25 --recovery-tactical-fraction 0.10 --output logs/az-v21-acquire-recover
```
Run a matched no-tactical and/or no-retention control separately.
The source path and bank paths must exist on the user's machine; the
remote connector cannot inspect those local weights and banks.

After a completed population run:
```powershell
python -u -B -m evaluation.run_az_ladder --population logs/az-v21-lr-screen/population.json --group last_population --round-robin --output logs/az-v21-ladder
```
This writes a separate database, not ratings/ladder.sqlite3. Use
--search in a separate output directory for search-assisted ratings.
The code changes have not been executed against the real Windows
native build, CUDA, or local datasets in the source editing environment.

## Frozen champion-guided MCTS experiment

Use the current DQN champion's greedy Q values (not a nested MCTS). The
expert is frozen, the root afterstates use public information only, and
exact legal action identities are aligned before softmax (temperature .15).
The expert distribution is blended with the AZ root prior at weights
0/.10/.25/.50. All internal nodes and value backups remain AZ-only.
No legal action is deliberately pruned by the adviser. ABI 9 unchanged.
Because cached internal priors cannot safely be overridden only at the root,
all six benchmark arms use fresh sessions each placement, including both
controls. Compare against these fresh controls, not only historical rerooted
results. This may increase latency. No integration into training defaults.

```powershell
git pull --ff-only
python -B -m unittest discover -s tests -p "test_az_guidance.py" -v
Get-ChildItem logs,best_models -Recurse -File -Filter *.pth | Where-Object { $_.FullName -match 'opens.recovery' }
# Set $champion to the verified actual DQN champion file from the listing.
python -u -B -m evaluation.run_az_guidance --model $model --champion $champion --output logs/az-v21-guidance
```

Six arms, 36 games each by default. Each completed arm writes its own
results.json and the root summary.json is refreshed after each arm. The
same command skips completed arms after verifying the protocol and hashes.
Interrupted arms restart. Optional --arms selects a subset; --full-panel
adds the archived CNN roster in a separate output directory. The runner
logs model disagreement and decisions overriding both root preferences.
Local CUDA/native integration tests remain to be run.

## Guide50 ranked PBT

December 23 matched fresh-root results (36 heuristic-panel games):
control 14–3–19, generated APP .3002, sent .2476; Guide50 25–0–11,
generated .3364, sent .2768, TSD/100 1.044, peak holes 9.19.
Use .50 root mixture, DQN softmax temperature .15, 64 simulations,
zero random root noise and deterministic selection. Freeze the DQN
expert and the round's archived AZ teacher. Only the AZ learners
receive optimizer updates. Independent selection and confirmation
remain unguided greedy; tactical collection also receives the expert
if enabled, but tactical validation stays greedy. Model hashes and
expert settings are pinned in the protocol and replay provenance.
No automatic official champion promotion. New output directory required.

```powershell
$source = "logs/az-v2-stabilized01/model_iter0009.pth"
$champion = "best_models/opens_recovery_20000/model.pth"
python -u -B -m rl.pbt.run_az_ranked_pbt --source $source --guide-champion $champion --guide-weight 0.5 --guide-temperature 0.15 --rounds 8 --screen-rounds 2 --collections 5 --games 6 --updates 50 --simulations 64 --noise 0 --temperature 0 --explore-pieces 0 --output logs/az-v21-pbt-guide50
```

Requires local historical CNN roster and complete anchor bank at the
existing default logs/mcts-distill-v14-bank. First two rounds retain all
six learners for LR screening, then bottom two inherit top two at the
end of round two and subsequent rounds. Default 8 rounds = 12,000
attempted gradient updates across slots, 1,440 collection games plus
independent selection and confirmation games. Both self-play seats may
contribute positions. The round's teacher is chosen from the independent
competitive archive. Resume with exactly the same arguments plus
--resume, optionally extending --rounds; an interrupted round restarts
with a new attempt directory. Existing output is never overwritten.
No tactical bank required for this competitive PBT run; retain offensive
and recovery battle strata. For separate tactical acquisition, provide
the certified bank and explicit tactical schedule at the beginning of a
new run. Local tests/training not executed remotely.
