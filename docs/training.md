# Training design and experiments

## Quick DQN validation

Fresh `rl.run_train` runs with periodic evaluation enabled default to `--eval-opponent panel`. The six frozen CNNs in `best_models/training_opponents.json` play at equal speed across balanced, combo and pressure rules. Each pair plays both seats with the same seed. Defaults are one seed (20000), 300 pieces and 36 games per checkpoint. Increase `--eval-episodes` to use more seeds. Validation stays disabled with `--eval-every 0`. The training opponent mix is independent.

The run stores opponent hashes and verifies the roster against the archive. Full resumes retain their original settings. Explicit `--eval-opponent all` runs the three legacy heuristics, with five seeds by default. TensorBoard reports decided win rate and wins over all games separately. Selection still ranks by wins over all games, median pieces and mean sent. The quick panel uses development seeds and does not update Elo.

## Residual-context architecture experiment

The user authorized testing a different CNN. `residual_context` keeps observation format4, the20x10 visible board and scalar-Q semantics. It adds deterministic row/column coordinate channels and conditions the spatial stem on the normalized scalar/action context. Three48-channel residual blocks use first-convolution dilations1,2,4 and GroupNorm; a1x1 projection reduces channels to8 without pooling away cell positions. Flattened spatial features and96 context features feed a256/128 head. There are618,761 trainable parameters versus3,476,802 in classic. Smaller parameter count does not itself prove better learning or faster throughput.

```powershell
python -m rl.experiments.run_architecture_experiment --output logs/residual-context-20261202
python -m tensorboard.main --logdir logs/residual-context-20261202/training --port 6014
```

This is fresh100k training, not a conversion of V4 weights. Original V4's mixed heuristics/rules, teacher/recovery settings, reward, replay, batch size, learning rate1e-4 and exploration schedule are retained; frozen self-play is disabled. Validation and full saves run every10k. The final comparison evaluates original V4, residual final and residual validation-best if distinct, on seeds76000-76002 and the99-game panel. One run does not establish an architecture effect. Inspect the supervisor's `status.json` and `training/stdout.log` for actual progress.

Weights and full checkpoints now carry an independent `architecture` tag. Missing tags mean classic, preserving older saved models. Resume restores that tag and rejects an explicit mismatch; active and frozen opponents use their own saved architecture. Observation versions3/4/5 retain their previous meanings. The default fresh architecture remains classic. The53-test suite and12-step GPU smoke checked inference, gradients, saved-weight reconstruction, exact CPU resumption, rejection of architecture switches, and GPU dynamic-opponent reconstruction before launch.

[Back to the project README](../README.md). Run commands from the repository root.

## Controlled experiment: remove self-play

The 100,000-step recovery pilot learned occasional clears and attacks but still lost all nine diagnostic games. The next experiment keeps its architecture, reward, mixed rules, heuristic mixture, recovery starts, teacher settings and exploration schedule. Only frozen-CNN opponents are removed:

```powershell
python -m rl.run_train --steps 100000 --seed 42 --profile mixed --opponent mixed --vary-rules --self-play-every 0 --self-play-probability 0 --save-every 10000 --eval-every 25000 --eval-episodes 5 --eval-seed 20000 --eval-max-pieces 300
```

Start fresh for this comparison. `--resume` deliberately restores the old experiment settings, including self-play. Validation runs 15 unassisted games every 25,000 placements: five seeds per profile against the balanced heuristic. It writes `validation/stepN.json`, TensorBoard `validation*` metrics and a weight snapshot. A final validation also runs when the requested total is not an interval boundary. Validation does not advance the training match or consume training RNG state.

`model_best.pth` is selected by validation win rate, then median survival, then mean sent garbage. Capped matches remain separate from wins. This selection rule favors consistency when all checkpoints lose; inspect per-profile results and attack counts too. Resuming preserves the selection history and copies the best weights when they are alongside the checkpoint. Keep those files together when moving a run.

Monitor median pieces, zero-clear fraction and peak holes alongside wins and attacks. `opening_q_bias` compares the first base Q estimate to that game's discounted base return; `terminal_q_mae` compares the last estimate to the terminal base reward. These are diagnostics for the evaluated opponent/seed distribution, not proof that a network or target formula is defective. Training also splits episode metrics by heuristic style versus frozen CNN, with guided/recovery/unassisted categories retained.

Use seeds 20000–20004 for checkpoint selection; reserve a different range, such as 30000–30019, for the final test. Do not keep tuning against that final test set. A single training seed cannot establish a reliable improvement; repeat a promising experiment with additional training seeds before scaling it up.

Training samples a rules profile and opponent style per match. Heuristic opponents have their own boards and use balanced, aggressive or defensive preferences; their relative placement rates are 1.0, 1.3 and 0.8. Their attacks are generated by actual clears, not arbitrary damage packets.

Every 10,000 steps, training snapshots the online CNN into a bounded pool. Once snapshots exist, 30% of newly started matches use a frozen earlier CNN as the opponent. `--self-play-every 0` disables snapshots; `--pool-size` and `--self-play-probability` control the mixture. Frozen opponents remain fixed for the match.

The base multiplayer reward remains +10 for a win, -10 for a loss, and zero terminal reward for a simultaneous draw or match cap. Intermediate attack/defense reward is `min(1, 0.05 * outgoing_lines + 0.025 * cancelled_lines)`. Cancelled and outgoing lines are disjoint. There is no raw line-clear or survival bonus.

## Recoverability and guided experience

The diagnosed first pilot received almost no positive feedback. New training therefore adds bounded potential-based recoverability shaping:

```text
Phi(board) = -min(4, 0.04 * holes + 0.005 * covering_blocks_above_holes
                    + 0.015 * max(0, visible_height - 12)^2)
extra_reward = recovery_weight * (discount * Phi(next_board) - Phi(current_board))
```

Only visible cells enter this calculation. Clean stacks below height 13 have zero cost; holes and their burial depth matter more than keeping every column low. The default `--recovery-weight` is 1; 0 disables it. Terminal potential is zero for losses, wins, draws and explicit match caps. This makes the discounted shaping rewards telescope to a constant for a fixed initial state instead of letting the agent farm reward by damaging and repairing its board. The loss remains negative even after terminal correction. Coefficients are an initial experiment, not a proven optimum.

Version-4 observations append the current weighted potential, shared by all candidates at a decision, so the CNN can represent the shaped Q-value offset. Raw shaped Q values should not be compared directly to version-3 Q values: `base_q = shaped_q + current_weighted_potential` is also logged.

By default, 30% of training matches begin with 2?4 garbage rows inserted through the real garbage mechanism on both boards (`--recovery-probability`). These are reachable recovery states, not hand-edited stacks or favorable piece queues. Separately, 25% of matches use the defensive heuristic for at most their first 32 learner placements (`--teacher-probability`, `--teacher-steps`). Those actual transitions enter the same one-step off-policy replay; the CNN is not given fake rewards or heuristic Q targets. The rest of each match returns to epsilon-greedy behavior. This supplies examples of useful placement and clearing before the CNN can discover them reliably.

Evaluation always starts from empty boards and uses the CNN alone. Neither teacher actions nor recovery-start advantages affect reported evaluation wins. Use zero recovery/teacher probabilities for controlled ablations.

Optimizer metrics are interval averages over real updates. Before warmup, only `training/updates=0` is emitted; Q/loss/TD values are not fabricated. Charts include actual Huber loss, TD error, target mean, shaped Q and base Q, plus separate base/recovery rewards. Episode metrics track peak holes/height and split guided, unguided recovery, and unassisted empty-board matches. Inspect unassisted episodes and fixed-seed evaluation to judge learning, rather than improvements caused by teacher assistance.

Replay stores a chosen candidate with its immediate reward and the next legal candidate set. Online selection and frozen-target evaluation are separated. Memory capacity defaults to 10,000 transitions because candidate sets are larger than individual observations.

## Opt-in version-5 observation test

The architecture/state audit found two version-4 ambiguities: a mini-spin single and an ordinary single could have identical CNN inputs despite different resulting back-to-back states; pending queues with equal totals and earliest arrivals could deliver different amounts at the next lock.

`--observation-version 5` adds 12 scalar features (64 total): resulting combo/back-to-back, mini/full-spin clear flags, predicted cancellation and outgoing damage, garbage due and inserted at the upcoming lock, total pending afterward, and cumulative due amounts at three later placement horizons. Current weighted potential remains the last feature. The visible board stays 20 rows; no future garbage holes or enemy moves are revealed. The existing CNN layers and base reward are unchanged apart from accommodating the additional inputs.

Immediate projections respect the actual learner/enemy lock clock, cancellation order, insertion cap, and clear-based blocking. Later horizons summarize currently pending packets after this action's cancellation; they do not simulate future actions or new attacks. This fixes the reproduced ambiguities without claiming a completely observable multiplayer state.

Defaults remain version 4 to preserve the ongoing self-play ablation. To run a bounded v5 pipeline check:

```powershell
python -m rl.run_train --observation-version 5 --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --max-pieces 3 --self-play-every 0
python -B -m unittest discover -s tests -p test_observation_v5.py -v
```

V5 weights/checkpoints are explicitly marked version 5. Evaluation chooses the matching encoding automatically; versions 3 and 4 remain evaluable. Resume restores version 4 or 5 and rejects an explicitly conflicting version. V4 replay cannot be converted into v5 by a resume flag: a v5 learning comparison needs a fresh run with the same training budget and validation seeds. Passing these regression and pipeline tests is not evidence of improved playing strength.

## Fixed-opponent continuation experiment

The opponent-diversity pilot branches the preserved V4 final full training checkpoint at 100,000 steps. Both branches continue to 125,000 with the same online/target weights, optimizer, replay, RNGs, current match, teacher/recovery settings, reward, observation format and epsilon schedule. Epsilon remains 0.05. The control uses heuristics; the experimental branch replaces 25% of newly started matches with a uniformly sampled frozen V4 75k, V4 final or V5 75k opponent. V5 final is excluded from the training pool. Neither branch performs architecture surgery or supervised tactics training.

Frozen replacements inherit the sampled opponent speed (balanced 1.0, aggressive 1.3, defensive 0.8 times learner speed), so the replacement changes policy rather than the speed distribution. Selection uses a separate checkpointed RNG. Each board uses its own model's observation format; the learner remains V4. The saved source match finishes unchanged before the first new selection. The 25% is a match-selection probability, not a guaranteed fraction of placements or completed games.

Use an explicit JSON file to branch into a new output directory:

```json
{"probability": 0.25, "seed": 61042, "models": ["logs/repertoire/v4_v5_baseline_20261201/v4_75k.pth", "logs/repertoire/v4_v5_baseline_20261201/v4_final.pth", "logs/repertoire/v4_v5_baseline_20261201/v5_75k.pth"]}
```

```powershell
python -m rl.run_train --resume <source-checkpoint.pt> --steps 125000 --output <new-run-directory> --branch-opponents <opponents.json> --device cuda --search-backend native
```

The control JSON has `probability: 0` and `models: []`. This explicit option requires a heuristic-only source and rejects overwriting its run. Frozen pool weights, active opponent, version, selection RNG and usage counts are stored in the full checkpoint. Normal resumption of a branch requires only `--resume`, `--output` and the desired total step count; omit `--branch-opponents` and do not reconfigure its opponent mixture. `opponent_usage.json` reports selected matches; TensorBoard separates each frozen opponent from heuristic styles.

`python -m rl.experiments.run_opponent_pilot --output <new-experiment-directory>` orchestrates both runs sequentially and saves weights every 5k steps. It preserves the inherited 25k-step training-validation interval. Afterwards, it evaluates baseline V4 final and both final branch weights against all three heuristics and all four frozen models, across three profiles and seeds 60000-60002, capped at 500 pieces. CNN matches swap seats at equal placement speed. The panel has 99 games per candidate (297 total), including 27 heuristic games and 72 CNN games. These seeds become inspected experiment data. This is a single continuation pilot, not evidence about variation across independently trained models.

Progress and errors are in the experiment's `status.json`, `<control|mixed>/stdout.log`, `stderr.log` and TensorBoard event files. `experiment.json` records the protocol and source hashes. Run TensorBoard with `python -m tensorboard.main --logdir <experiment-directory> --port 6009`. If interrupted, each branch's `checkpoint_latest.pt` supports ordinary resumption; do not rerun the supervisor over an existing experiment. The preserved repertoire and source training run remain untouched.

## V6: lower-learning-rate continuation

The completed opponent pilot showed regression after continued training. Its mixed105k candidate matched original V4's 29 wins in a separate 60-game confirmation, with 28 losses versus V4's 25; it did not establish an overall improvement. V6 tests whether smaller updates retain more of the competent baseline while learning against varied opponents. This is a hypothesis, not an established diagnosis.

V6 starts from original V4's full 100k state and continues to 125k with the same 25% frozen pool and selection seed 61042. Adam's learning rate changes from 1e-4 to 3e-5; accumulated moments, replay, target network, RNGs, exploration, architecture, rewards and teacher/recovery controls are retained. The completed 1e-4 mixed branch is the reference, so it is not retrained. The experiment name V6 does not indicate a new observation format: its CNN still uses format 4.

```powershell
python -m rl.experiments.run_opponent_pilot --v6 --output logs/cnn-v6-low-lr-20261201
```

Use a new output directory; do not rerun this supervisor over an existing experiment. Its `branch.json` contains the opponent settings plus `learning_rate: 0.00003`, `eval_every: 5000` and `save_best_checkpoint: true`. `--branch-config` and `--branch-opponents` are aliases for this explicit resume experiment mechanism. Unknown settings are rejected. Ordinary resume restores the saved optimizer learning rate and validation controls.

Validation uses the existing 15 cases (seeds 20000-20004, three profiles, balanced heuristic, cap 300) every 5k steps. The original 100k validation best remains eligible. Alongside `model_best.pth`, `checkpoint_best.pt` preserves the actual best step's full resumable state, including the starting baseline with the new branch settings. Check `best_checkpoint.json` for its step. Full checkpoint writes use a temporary file and replacement to preserve the previous checkpoint if a write is interrupted.

After training, the supervisor evaluates original V4, the previous mixed105k candidate and V6's validation best on the same 99-game panel using seeds 62000-62002 and a 500-piece cap. It includes all three heuristic styles and all four preserved CNN opponents across the three profiles; CNN matches swap seats at equal speed. These confirmation seeds become inspected data. A two-placement pipeline smoke used seed 62000 before training, without selecting models or tuning strength. V5 final is excluded from training, but is already a known evaluation opponent.

`status.json` records the active stage; `training/stdout.log` and `training/stderr.log` contain trainer output. Monitor with:

```powershell
python -m tensorboard.main --logdir logs/cnn-v6-low-lr-20261201/training --port 6010
Get-Content logs/cnn-v6-low-lr-20261201/training/stdout.log -Tail 10 -Wait
```

To resume an interrupted training stage, use `rl/run_train.py --resume <training/checkpoint_latest.pt> --output <training-directory> --steps 125000 --device cuda --search-backend native`; do not pass the branch JSON again. The supervisor does not automatically resume its subsequent confirmation stages after interruption. Best-state resumption similarly accepts `checkpoint_best.pt` and should use a separate output directory to preserve the completed experiment.

### V6 results and decision drift

V6 completed without establishing an improvement. The confirmation panel on seeds 62000-62002 produced:

| Candidate | Wins | Losses | Caps | Outgoing lines per piece |
| --- | ---: | ---: | ---: | ---: |
| Original V4 final | 48 | 50 | 1 | 0.183 |
| Previous mixed105k | 46 | 44 | 9 | 0.198 |
| V6 validation best105k | 32 | 63 | 4 | 0.181 |

These are 99 games per candidate, but only three seed IDs and one trained run per experiment. They do not establish a universal learning-rate effect. V6 final125k was not included in this panel; its separate 15-game validation regressed to 1 win/11 losses/3 caps, versus the starting V4's 1/6/8. The current selection rule chose V6 105k over 110k because equal win rates are broken by median game length, even though 110k had fewer losses. The rule was left unchanged during the comparison.

The read-only diagnostic `logs/diagnostics/diagnose_v6_drift.py` scored V4, V6 best and V6 final on 1,093 identical positions collected from six games: seed 20000 across three profiles, driven separately by V4 and V6 final. Best105k changed V4's action on 32.4% of positions; final125k changed it on 57.1%. Comparing candidate-centered Q values confirmed changes in relative rankings, not just a common value offset. These correlated positions are diagnostic examples, not 1,093 independent performance trials.

Six saved positions were selected as the first V4/V6-final disagreement at or after placement 75 in each trajectory. From cloned boards, queues, opponent state and RNGs, each distinct proposed first move was followed by both V4 and V6-final policies for up to 60 moves. Results included harmful and beneficial substitutions. For example, in V6's balanced trajectory, replacing its move with V4's while retaining V6 for subsequent moves avoided the death at 46 further placements and survived the 60-move horizon. Conversely, V6's move on its pressure trajectory improved the measured return under both continuation policies. Candidate hole counts alone did not explain these differences. The horizon is not a terminal cap, and partial returns are not full Q targets.

The 10k replay buffer fully replaces source experience by 110k. At V6 final, negative terminal transitions occupied 0.88% of the buffer and 2.08% of sampling probability; replay was not dominated by terminal failures. This does not rule out subtler sampling effects or prove forgetting. A controlled source-replay retention experiment is the proposed next step, with original V4 retained as baseline. No new training, reward changes, architecture changes or ensembles were introduced by this diagnosis.

Detailed traces, cloned positions, paired results, replay statistics and figures are in `logs/diagnostics/v6_drift/`; `report.json` consolidates the findings. All six saved clones reproduced candidate observations/movement paths and the original next step's reward and board health.

## Source-replay retention pilot

The follow-up tests whether keeping old experience helps preserve useful behavior during continuation. It starts from original V4's full 100k checkpoint and stops at 110k. Learning rate remains 1e-4, matching the completed mixed-opponent control; the fixed opponent mixture remains 25%. The CNN, reward, optimizer moments, target network, initial match, exploration and teacher/recovery controls are unchanged.

```powershell
python -m rl.experiments.run_opponent_pilot --retention --output logs/replay-retention-20261201
```

The explicit branch JSON adds `replay_retention_fraction: 0.2`, `eval_every: 5000` and `save_best_checkpoint: true`. Each replay draw independently chooses the retained bank with probability 20% and the rolling buffer with probability 80%; individual batches need not have exactly that ratio. The retained bank holds the 10k source transitions. The separate 10k rolling buffer starts with the same experience and is overwritten normally, so source experience initially appears in both pools. At 110k, the rolling buffer contains only the new continuation's transitions. This adds storage for up to 10k extra transitions, not extra optimizer updates or a larger batch.

Both pools use prioritized sampling with alpha 0.6. Source transitions stay fixed, but source priorities are updated from current TD errors and targets are recomputed with the current online/target networks. This is ordinary replay of old experience, not supervised imitation or frozen Q labels. With beta 0.4, importance weights use `(N_pool * P_within_pool)^(-beta)`: the desired 20/80 mixture cancels against the sampling mixture in the ratio. Weights are normalized once over the combined batch, not separately per pool. Source/rolling draw counts appear in `replay_retention.json` and TensorBoard.

Validation at 105k and 110k uses the existing 15 cases and unchanged selection rule. Full checkpoints preserve both pools, independent priorities, counters, and RNG state. `checkpoint_best.pt` remains available even if the endpoint regresses. Ordinary resume needs no new branch JSON and restores retention from the checkpoint; old checkpoints without retention retain their existing behavior. Full checkpoints can grow to roughly twice the replay storage of an ordinary run.

After training, the supervisor evaluates original V4, the existing mixed110k control and retention final110k on seeds 63000-63002: 99 games per candidate, all three heuristic styles and four preserved CNNs, three profiles, swapped CNN seats, cap 500. The primary comparison uses matched training endpoints rather than giving only the new experiment checkpoint selection. These new seeds become inspected once evaluated. This is one retention pilot, not proof of a general retention effect; additional training or changes need review of its results.

```powershell
python -m tensorboard.main --logdir logs/replay-retention-20261201/training --port 6011
Get-Content logs/replay-retention-20261201/training/stdout.log -Tail 10 -Wait
```

Use `status.json` for the active training/evaluation stage. If training is interrupted, resume `training/checkpoint_latest.pt` to total step 110000 with `rl/run_train.py`; do not rerun the supervisor over the existing experiment directory. Its evaluation stages require separate continuation after an interrupted supervisor.

## Search-guided experiment pair

The user authorized two experiments aimed at improving decisions: distill short local-search choices into original V4, then continue that same student for 5k RL placements. These are experiments, not a demonstrated improvement or explicit named-tactic instruction.

```powershell
python -m curriculum.distillation.run_search_experiments --output logs/search-guided-20261202
Get-Content logs/search-guided-20261202/stdout.log -Tail 10 -Wait
```

The teacher ranks V4's top six candidates plus aggressive/defensive heuristic alternatives by three-placement own-board rollouts. Continuations use frozen V4; two independent garbage samples resolve currently pending packets. Root hidden rows are blanked and the unseen bag is replaced with unknown markers. All simulated placed pieces come from the current piece, hold and known preview; simulated future observations retain unknown queue entries as -1. The real bag order, RNG and future opponent attacks are not available to search. Existing opponent context is held fixed. Thus this is an approximate local planner, not a full battle tree.

The pilot compares V4 and the teacher on seed71000 across three profiles, capped at 150 pieces. It stops obvious failures (teacher loses all three games and achieves under 60% of baseline placements), but a pass does not establish strength. Collection uses mixed profiles/opponents, varied rules and legal recovery starts, seeds starting70000, alternating V4-driven and partly teacher-driven games. It labels every fourth placement, for up to 2400 examples or 45 minutes. Episodes with index modulo5 equal to4 are reserved for teacher-agreement checks.

The supervised phase uses 2000 updates, batch16 positions, learning rate1e-5, KL toward soft rollout-score preferences (temperature0.2), and an MSE anchor to original V4 Q-values. Adam is explicitly reset for this objective; the CNN architecture is unchanged. Validation at halfway and final uses the existing 15 cases. Experiment A is the final distilled network. Experiment B begins from exactly that network and optimizer, explicitly synchronizes the target, restores original V4 replay/current match, and performs 5000 RL placements at1e-5 with20% source replay retention and25% frozen-opponent selection. The full transition checkpoint is recorded in `distilled/checkpoint_latest.pt`.

After both phases, original V4 and both final experimental networks receive the same99-game panel on seeds72000-72002. These seeds become inspected experiment data once evaluated. The supervisor and phases run sequentially; GPU memory from distillation is released before the RL subprocess. `protocol.json`, `teacher_pilot.json`, `dataset.json`, `distillation_validation.json`, `heldout_teacher_agreement.json`, and `evaluation/*/results.json` record the evidence. The supervisor is not restartable over existing outputs; a saved RL checkpoint supports ordinary trainer resumption. Existing source models are preserved.

The completed panel gave original V4 55 wins/40 losses/4 caps, distilled final47/41/11, and distilled+RL final47/46/6. Outgoing lines per piece were .1920, .1899 and .1993 respectively. Neither final experiment established an overall improvement. The distilled model did well against V5 final (15/2/1), but lost ground in other matchups. On the same371 held-out teacher positions, original V4 agreed with the teacher's top action51.5% of the time, compared with the student's46.1%. This is evidence that this teaching run did not improve top-action imitation, not proof of insufficient CNN capacity. Its strong Q-value anchor and soft preference objective are candidates for further investigation; causation is not established. The promising halfway checkpoints remain saved but were not included in this endpoint comparison. All phases exited successfully and all source models remain preserved.

## PPO population-based training

The bounded PBT experiment begins from the preserved PPO100k full-state checkpoint and creates six branches: two independent seeds for each of the previously tested learning rates (`1e-4`, `3e-5`, `1e-5`). Each receives40k additional placements, to a total of140k. Only learning rate is mutated. PPO architecture, reward, rollout/KL controls, opponent mix and Adam moments on exploitation remain unchanged.

```powershell
python -m rl.pbt.run_ppo_pbt --output logs/ppo-pbt-new
```

Training and evaluation are sequential to avoid GPU contention. Every10k placements, each candidate is evaluated on the same18 heuristic games: two seeds, three rules profiles, three heuristic styles, cap300. The top half is protected; a bottom-half member is replaced only if another candidate has at least three more wins and at least three fewer losses on that matched panel. This operational gate is not a significance test, and repeated selection on the same cases can overfit. Exploitation copies the donor's policy and Adam state, preserves the recipient's RNG streams, and mutates the learning rate to one of the other tested values. Source checkpoints are not overwritten.

The best selection-panel candidate is preserved, then compared with the PPO100k source on a separate99-game panel (seeds89000–89002, cap500, all three heuristics and four frozen CNN repertoire opponents, with CNN seats swapped). The final panel is confirmation evidence, not an automatic promotion rule. Wins, losses and caps remain separate. Inspect `status.json`, `summary.json` and the per-stage logs; an interrupted supervisor is not restartable over its output directory, though each completed member checkpoint can be resumed separately.

## Linear-Q learning and PBT

The five-feature CEM policy only ranks immediate placement summaries. `tetris_ai.linear_q` is a separate learner that estimates candidate values with one-step Double DQN, prioritized replay, and a frozen target model. It stores only five normalized placement features per candidate and excludes opponent-only summaries. It does not change `rl/run_train.py`, CNN checkpoints, or heuristic presets.

The bounded CPU calibration tries three learning rates from the balanced initial policy on three matched seeds. It checks finite updates and reports losses and coefficient changes; it is optimizer smoke evidence, not a strength result:

```powershell
python -m rl.experiments.calibrate_linear_q --output logs/linear-q-calibration-new
python -B -m unittest discover -s tests -p "test_linear_q*.py" -v
```

The authorized PBT run starts six learners from the balanced, aggressive, and defensive heuristic weights. It trains two 5,000-placement rounds (60,000 placements total), using the calibrated rates `1e-4`, `3e-4`, and `1e-3` and a ranked 3/2/1 branching allocation. Training uses equal-speed multiplayer, mixed rules and heuristic opponents, a 25% frozen-CNN opponent mix, and otherwise fixed learning controls. Recovery shaping/starts and teacher moves are disabled. Use a new output directory:

```powershell
python -m rl.pbt.run_linear_q_pbt --output logs/linear-q-pbt-new
```

Each source and candidate is selected on the same 33-game panel (three profiles, three heuristics, four frozen CNNs, cap300). Wins, losses, and caps are reported separately; selection ranks wins, then fewer losses, then attack per piece. The selected candidate is compared against the CEM policy and balanced heuristic on a separate 180-game-per-policy panel with three heuristics, seven tournament CNNs, three profiles, seat swaps, and cap500. This is one bounded PBT population, not a replicated strength claim. Inspect `status.json`, `protocol.json`, per-round summaries, and final comparison artifacts; preserve the output and all source model files.
