# Permanent seven-bag search: MCTS pilot and V7.2

The existing beam planner is unchanged by default. Select `method='mcts'` in the shared bag planner (also accepted by evaluation.evaluate_model's planner dict). Both use public seven-bag tracking from a known boundary, common sampled future streams per candidate, masked opponent summaries, known pending garbage, and no new opponent actions inside imagined continuations. Replan after each actual placement. Seven placements are a target horizon, not seven fully observed pieces: five preview slots, empty hold draws and newly revealed pieces can require sampling. Scenario-conditioned future decisions are optimistic, not an exact information-set solution.

PUCT uses softmax Q priors, mean discounted-return backups and progressive widening. Every completed simulation rolls to depth seven or termination, using actual simulated reward and one leaf Q plus recovery potential (same reward/discount as beam). Equal rounds per root/scenario; default four root candidates, two scenarios, four rollouts per root/scenario. Root selection averages the best discovered return in each scenario (matching beam's optimistic objective), not visit count. Optional root_backup='mean'. Finite budgets, Q-guided root shortlist, no random full-game playouts. Deadline is soft, checked between calls, compares only completed equal rounds, otherwise greedy fallback. No cross-placement tree reuse or branch-wide GPU batching yet. Existing beam remains a baseline. No live client integration.

Run targeted tests and a small matched pilot:
```powershell
python -m unittest discover -s tests -p "test_mcts_search.py"
python -u -B -m evaluation.evaluate_mcts --episodes 1 --max-pieces 8 --root-width 2 --scenarios 1 --simulations 2 --output logs/mcts-smoke.json
python -u -B -m evaluation.evaluate_mcts
```
Default pilot two matched games per arm, balanced profile and opponent, 50-piece cap. Beam and MCTS depth seven, same root/scenario counts, distinct expansion budgets; compare elapsed seconds, mean/p95 decision latency (candidate generation plus inference/search), expansions, aggregate generated/sent APP and actual TSD/TST/Tetris counts. Not an equal-time comparison or Elo. MCTS optional --time-limit-ms affects MCTS only. Simulator placement rate fixed; elapsed CPU/GPU planning time is not charged in-game.

V7.2 starts V7.1 moderate rate update3000 with fresh Adam/replay, no anchors. Explicit 1e-5 acquisition-only exception; DQN unchanged. 65% existing V7.1 certified trajectory training, 35% bounded MCTS-driven actual battle placements, with independent training-game seed 76200. No new dataset collection or RL. MCTS root supervision uses only equally searched roots separated by at least .05 discounted return; up to two pairs, prioritize correcting greedy. Masked input for these pairs matches planner usage. Named sampled TSD is logged separately from actual TSD; sampled futures are never treated as observed teacher paths. Actual subsequent board/queue/garbage are observed and replanned. Existing V7.1 suffix horizon and validation are maintained (initial opening four); actual search-driven trajectory decisions are learned at their real roots. Model updates between turns; checkpoint restores current match, tracker, Adam, replay, sampling and RNG. Do not claim permanent skill or promote on development metrics. Search-assisted evaluation must remain separate from greedy evaluation.

```powershell
python -u -B -m scripts.run_curriculum_v72 --execute --updates 4 --report-every 2 --search-fraction 1 --root-width 2 --scenarios 1 --simulations 2 --calibration 2 --eval-n 4 --anchor-count 8 --output logs/v72-smoke
python -u -B -m scripts.run_curriculum_v72 --execute
```
Default 1000 attempts, report every 250, output logs/v72-mcts-acquisition/lr_1e-05/history.json and comparison.json. Resume with same options plus --resume; may extend total updates. Keep source weights intact. Compare the pilot before committing to curriculum; no automatic promotion or subsequent phase.
