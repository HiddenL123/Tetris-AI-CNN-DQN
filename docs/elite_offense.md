# Elite opponents and generated attack

## Manual launch

Run from the repository root. The launcher defaults to a read-only plan. It never starts a service or schedules a job. The first command prints all paths, hashes, seeds, hyperparameters and evaluation inputs. The second also runs CPU inference checks without optimization.

```powershell
python -m rl.experiments.elite_offense --plan-only
python -m rl.experiments.elite_offense --verify
```

Use **one** of the following commands when ready. Separate single-arm launches use distinct directories. The full launch produces a single matched comparison across all four arms.

```powershell
python -m rl.experiments.elite_offense --execute --branches B --output logs/elite-B
python -m rl.experiments.elite_offense --execute --branches D --output logs/elite-D
python -m rl.experiments.elite_offense --execute --branches A --output logs/elite-A
python -m rl.experiments.elite_offense --execute --branches C --output logs/elite-C
python -m rl.experiments.elite_offense --execute
```

For a smaller experiment, preview the following plan and add `--execute` only when ready.

```powershell
python -m rl.experiments.elite_offense --branches BD --seeds 1 --steps 5000 --interval 5000 --output logs/elite-small --start logs/dqn-recovery-12500-run02/model_step45000.pth --lr 1e-6 --attack-weight 0.05 --speed 1 --elo-seeds 0
```

## Resume and monitoring

```powershell
python -m rl.experiments.elite_offense --resume --execute
python -m rl.experiments.elite_offense --resume --execute --output logs/elite-B
python -m tensorboard.main --logdir logs/elite-offense-01 --port 6008
```

Only resume trusted runs. Resume uses the saved plan and rejects configuration overrides. Use the original output path. The launcher validates weight and panel hashes, bank signatures and state ownership. It restores the latest saved placement boundary including optimizer, target, replay, active opponent, opponent sampler, clocks, match and RNG state. An interruption before the first checkpoint requires restarting that seed from its initial weights. A completed training run skips training on resume. Evaluation reuses completed sections and resumes frozen matches individually.

Weights, TensorBoard events, exposure summaries and evaluation records go under `logs/elite-offense-01/<branch>/seed_<seed>/`. The top-level folder holds the plan, status and CSVs. Full training states go to `D:/Tetris_AI_states/<output-name>/<branch>/seed_<seed>/checkpoint_latest.pt`. The last state of each run remains available. Use `--state-root` to change the parent before launch. Allow about 15 GiB for full states and temporary replacement, plus at least 1 GiB for logs and weights. A new experiment requires unused destinations.

## Design

The provisional source is `logs/dqn-recovery-12500-run02/model_step50000.pth`. It uses `combined_pruned_v1`, observation v4. The launcher preserves the checkpoint architecture and model config. A true classic CNN requires compatible classic weights selected with `--start`. Every arm inherits identical weights, starts at step zero with fresh Adam, empty replay and synchronized target, and uses the same seed list. No teacher, replay retention, self-play snapshots, exploitation, mutations or model promotion occur.

|Order per seed|Opponents|Additional reward|
|---|---|---|
|B|Elite mixture|0|
|D|Elite mixture|0.05 × generated attack|
|A|Uniform heuristics|0|
|C|Uniform heuristics|0.05 × generated attack|

Defaults are seeds 42, 43 and 44, 20,000 placements per run, 5,000-placement reports and checkpoints, CUDA, native search and four CPU threads. The 12 runs total 240,000 learner placements. The DQN retains one-step Double DQN, discount 0.99, target interval 1,000, constant epsilon 0.05, 10,000 replay slots, 2,000 warmup, batch 32, candidate batches of 256 and optimization every four placements. Mixed rules with variation, recovery probability 0.3, recovery weight 1 and a 1,000-placement training cap match recovery. The prior recovery plan allowed 30% historical self-play after snapshots became available. A and C isolate heuristics. Adam defaults to 1e-6. Initialization, restored groups and every optimizer step must match the planned rate within (0, 3e-6].

The original per-placement base reward includes min(1, 0.05 × sent + 0.025 × cancelled) plus 10 for a win or −10 for a loss. Recovery potential shaping remains unchanged. C and D add the coefficient times the learner's raw generated-counter increment, including cancelled attack. Recovery 50k's 96 frozen games averaged 0.3232 generated, 0.2409 sent and 0.0822 cancelled per placement. A 0.05 coefficient contributes about 0.0162 per placement at that mix, compared with about 0.0141 in original attack shaping before its cap. Four generated lines add 0.20 even if fully cancelled. No ratio, named tactic, chain bonus or single penalty was added.

## Opponent draws and verification

The [pool file](../rl/experiments/elite_pool.json) pins each frozen CNN by SHA-256. Change it with `--pool` before starting a new plan. B and D draw at game start, including the very first game.

|Opponent|Game probability|
|---|---:|
|Recovery 40k|15%|
|Recovery 45k|20%|
|Recovery 50k|20%|
|S1 20k|15%|
|S1 5k|10%|
|S1 10k|10%|
|Pilot primary 10k residual|5%|
|Balanced, aggressive, defensive heuristics together|5%|

The residual model was the next highest active CNN after the S1 trio at about 1282 Elo. The heuristic share is split evenly. All arms use equal PPS by default, including the heuristics. `--speed` scales all opponents. Each CNN is loaded once per learner. The roster in TensorBoard and `exposure.json` identifies every file and weight hash. Counts include starts, completed outcomes, learner placements, replay insertions, CNN and heuristic decisions, enemy placements, generated and sent APP for each side, and reward components. APP includes in-progress games. Win rates use completed games.

## Evaluation and selection

After each independent training run the launcher evaluates every saved interval and the final step, before starting the next run. Reports use the same seeds across all branches. Evaluations have no learning or teacher guidance.

- New plans share games between the six training CNNs and Frozen Benchmark V1. Both use equal PPS, three profiles, both seats, seed 914520 and a 1,000-placement cap. Three opponents have identical weight hashes, so the 36 panel games and 48 frozen games require 66 distinct matches. Only frozen opponents contribute to Elo. Additional `--elo-seeds` apply to frozen ratings alone. With `--elo-seeds 0`, the standalone panel uses seed 20000 and a 300-placement cap. The ladder stays untouched.
- Older plans keep separate schedules and retention on resume. Their 300-placement panel scores use a different seed and cap. Use independent confirmation for promotion.
- Solo uses the same three profiles, seed 20000, static empty opponent context and 1,000 placements with no incoming garbage. Compare it with competitive play to separate construction skills from incoming garbage opportunities.
- Curriculum retention is off by default. Add `--curriculum-retention` when measuring retention. This uses 500 natural validation cases and 250 controls in the certified bank, plus the 500 evaluation-only cases in the independent importer's train folder. No bank data enters replay. Success means a full T-spin Double within the certified horizon. Safe success applies the existing endpoint filter. Depth zero is certified first-action accuracy. Later depths evaluate certified continuation nodes independently of the model's rollout. An unlisted action has unknown quality. Controls include survival, agreement and health changes.
- Competitive and solo records include raw outcomes and length. Decided rate is wins divided by wins plus losses, undefined without decisions. Overall win fraction includes caps and draws in the denominator. Survival means the learner board did not top out. Health uses visible peak height and holes. APP uses total attack divided by total learner placements. Attack size counts include zero. Drought is the longest run of zero generated attack.
- Ordinary singles, doubles and triples exclude spins. Four-line clears, full spins by line count and minis by line count have separate counters. Zero-line spins count separately. Each frequency uses 100 placements. Excavation is an overlapping classification based on actual inserted-row tags. A mixed clear counts as excavating if at least one garbage row is removed. Clean lines count non-garbage rows even in mixed clears. Chain length counts consecutive qualifying clears with non-clears allowed. Uptime is the fraction of placements ending with a positive B2B chain. Combo and B2B attack are components of generated attack under the active rules.
- `checkpoints.csv` and `branch_means.csv` report competitive, solo and optional retention metrics. Pareto flags maximize competitive generated APP and frozen Elo, falling back to all-game win fraction when an Elo value is unavailable. The 0.40 APP flag is descriptive. Check the number of completed seeds before comparing means. `matched_effects.csv` uses complete four-arm seed and step groups. It averages B−A and D−C for the opponent effect, C−A and D−B for the reward effect, and computes (D−C)−(B−A) for the interaction.
