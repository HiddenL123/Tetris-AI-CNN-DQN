# Internal competitive ladder

## Recorded matchup analysis

Run `python -m evaluation.cyclic_elo --output logs/cyclic-analysis` with SciPy installed. Choose a new output directory. The command reads active competitors from SQLite in read-only mode. Only decided results contribute to fitting. It uses the balanced heuristic at 1000 with the same 600-point prior as the ladder.

The implementation fits [multidimensional Elo](https://arxiv.org/abs/1806.02643) by regularized maximum likelihood with eight deterministic restarts. Each policy has base strength r and two coordinates x and y. For A against B, log odds are (rA − rB) / (400 / ln 10) + xA yB − yA xB. The default coordinate penalty is 2, configurable via `--penalty`. Coordinates have no intrinsic play-style labels.

`ratings.csv` ranks base strength. `matchups.csv` gives A's probabilities and the interaction in Elo points only for observed, decided pairings connected to the anchor. `cycles.csv` lists strict A over B, B over C, C over A majorities in that order. Shared seeds have decided games on all three edges. Matching seeds reproduce all three majorities. Neither statistic establishes significance.

`summary.json` compares log loss and Brier score by leaving out one seed across all profiles and seats. Only pairs with other decided seeds in the training graph are scored. The pooled scores weight each eligible game equally. Single-seed matchups can contribute to the full-data fit but cannot validate it. This diagnostic excludes separate frozen evaluation runs.

## Estimate a checkpoint against frozen ratings

```powershell
python -m evaluation.run_frozen_elo logs/dqn-recovery-12500-run02/model_step40000.pth --device cuda
```

This evaluates one trusted weights file without registering it or writing to the ladder. Use `--plan-only` to check hashes and see the schedule. The default CPU run and optional CUDA run use Benchmark V1, with seven frozen CNNs and the balanced heuristic. Each plays three profiles, two seeds starting at 914520 and both seats at equal speed. The cap is 1,000 placements. Identical model hashes are excluded to avoid self-play. Use `--seeds 1` for 48 games or increase the seed count for more evidence. Use fresh seeds for independent confirmation.

Repeat the same command after an interruption to resume. The printed directory under `logs/frozen-elo` contains `protocol.json`, `games.json` and `summary.json`. Choose an empty `--output` for a separate run. Treat results as provisional until `complete` is true.

The estimate uses fixed opponent Elo values and a Gaussian prior centered on 1000 with standard deviation 600. Only wins and losses contribute to the likelihood. No decisions means no rating. The approximate 95% interval uses local curvature and treats games as independent and opponent ratings as known. It can understate uncertainty with repeated seeds, few decisions or one-sided results. Compare estimates using the same frozen benchmark and report caps and draws separately.

Extract the bundle into the repository root. No additional dependencies beyond the project's existing requirements.

## Initial tournament and future additions

```powershell
python -m evaluation.run_ladder_tournament --plan-only
python -m evaluation.run_ladder_tournament --seeds 3
python -m evaluation.run_ladder leaderboard
```

The plan-only command registers weights but does not load policies or start matches. Discovery uses the archive convention `best_models/<name>/model.pth` recursively, plus loose `.pth` files directly inside `best_models/`; full-state checkpoints are ignored. Only trusted compatible policy weights should be in these locations. Identical byte hashes are registered once. Retired models are skipped. If a name is reused for different weights, the new identity gets a hash suffix. Keep archived weights immutable.

Every pair of active discovered models and active v1 heuristics plays six games per seed: three fixed profiles, swapped seats, both at 1 PPS, cap 1000, no exploration or training. Anchor matches are scheduled first. Three seeds means 18 games per pair. Five seeds gives 30. With many models a round robin can be expensive; inspect the plan. Avoid running competing GPU jobs concurrently.

Each completed game is committed to `ratings/ladder.sqlite3` immediately. If interrupted, rerun the same command. After adding new archived models, rerun with the same seed and seed count; old match keys are skipped. Increase `--seeds` to add more games using the same starting seed. The default starts at 119000. Check that these seeds are appropriate for evaluation; previously inspected seeds are not untouched test data.

`ratings/leaderboard.json`, `leaderboard.csv` and `tournament_status.json` are generated beside the database. Leaderboards update after each pair, and the status after each game. APP is aggregated by actual placements, including cancellation in generated APP. Back up the database permanently. The CSV and JSON are derived exports, not the primary match history.

## Individual commands

```powershell
python -m evaluation.run_ladder register --model best_models/example/model.pth --name example
python -m evaluation.run_ladder evaluate --model example --against heuristic_balanced_v1 --seed 119100 --seeds 5
python -m evaluation.run_ladder leaderboard --json
python -m evaluation.run_ladder retire example
```

Retirement never deletes weights or results. Retired competitors can be unavailable forever, including the anchor, provided the decided-match graph stays connected to its historical record.

## Rating assumptions

Regularized Bradley–Terry on decided games; balanced heuristic v1 fixed at 1000. True draws and caps are excluded from the fit and reported separately. A 600 Elo Gaussian prior centered on 1000 yields finite estimates for undefeated models. Disconnected competitors remain unrated. Standard errors derive from the penalized Hessian, not seed-cluster bootstrap. The scale is internal, not human TETR.IO rating. Non-transitive matchup strengths and cap rates remain important.

The historical v1 heuristic coefficients are frozen inside the ladder adapter. This equal-speed protocol differs from historical panels with aggressive/defensive speed handicaps. Do not import those results into this database. If simulator semantics, cap, profile or speed change, use a separate versioned protocol/database. Old match metrics produced by the original ladder's game_step counter may overcount first empty holds; this bundle corrects placement counts for new games without modifying old rows. Ratings themselves were unaffected by that metric bug.

External engine adapters and automatic PBT integration are not included. No training, promotion, or checkpoint modification occurs.
