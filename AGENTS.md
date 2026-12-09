# Project instructions

## Goal and current baseline

- Build a strong multiplayer Tetris CNN with purposeful offense, safe recovery and adaptable tactics, not just passive survival.
- Current user-selected baseline: `best_models/combined_prune25_55k_20261208/model.pth`; preserve the 5k pruned champion as an alternative. Verify local paths and manifest before use. Architecture: `combined_pruned_v1`, with inherited classic and Context-Spatial branches.
- Prefer inherited weights, ranked PBT and tactical curricula over expensive scratch training. Prioritize hole prevention, efficient downstacking and consistent offensive setup construction. Named tactics are opt-in curriculum work; preserve unconventional viable strategies and teach safe abandonment.
- Historical experiments and seed usage: [docs/experiment_history.md](docs/experiment_history.md). Read only relevant sections when needed; do not load the entire history by default. Historical instructions to launch or continue experiments are not current authorization. Verify live run status locally.

## Organization

- Root: permanent CLI entry points. `tetris_ai/`: reusable implementation. `scripts/`: disposable experiment runners. Permanent code and tests should not depend on disposable scripts; extract shared helpers before deleting them.
- `best_models/`: protected model archive; `logs/`: local run artifacts; `tests/`: regression tests; `docs/`: methods and experiment history.
- Generalize existing code before adding another hardcoded runner. Keep README and CLI help synchronized. Avoid unnecessary class/module renames because full checkpoints serialize Python objects.

## Model and training safety

- Never overwrite archived weights or hard links, delete user checkpoints, or disturb an active training process without explicit authorization. Use new output directories; verify archive hashes. Inspect filenames/configs before loading large replay states. Load only trusted full checkpoints.
- Preserve legacy loaders, architecture tags, observation versions, `model_config`, optimizer/replay compatibility and model behavior. Reject incompatible resume/copy. Do not silently change rewards, observation semantics, discount, replay, target synchronization or training controls.
- One-step Double DQN: online network selects next legal candidate; target network evaluates it. Do not silently substitute afterstate or multi-step targets.
- Distinguish weights-only restart (step 0, fresh Adam/replay, target=online) from full-state resume. Ranked PBT copies online/target/Adam/replay exactly, preserves recipient streams on exploitation and resets match/logging windows. Align target-sync phase; use matching model configs and frozen opponent pools. Preserve source models and selected champions before scoped cleanup.
- No long training, live-client playback or automatic promotion without explicit request.

## Engine and learning invariants

- Engine: 22 rows, CNN and board health: 20 visible rows. Keep candidate prediction, fast placement and legal movement playback equivalent; retain spin-eligible paths, SRS kicks and hold legality.
- Keep varying rules in observations; generalized profiles and placement clock are not exact client implementations. Preserve garbage delay/caps/blocking, combo/B2B, perfect clears and `generated = cancelled + sent`.
- Long-term policy should be opponent-blind. Legacy v4/v5 include opponent height/pending/rate; do not silently remove them. Bag planning masks these fields, assumes no future opponent moves, resolves known pending packets and replans every placement.
- Recovery shaping: `gamma*Phi(next)-Phi(current)`, visible cells only, terminal potential zero including caps. Do not clip shaping differences. Separate base and recovery rewards; log optimizer metrics only on actual updates. Recovery starts use legal garbage insertion; teacher transitions must be real and teacher disabled in evaluation.
- Full resume restores boards, RNG, packets, timing, opponent pool, replay, optimizer, target, teacher and metric accumulators.

## Evaluation and verification

- Report wins/losses/caps/draws separately; decided win rate = W/(W+L), undefined if no decided games. Keep historical selection score semantics unless explicitly changed.
- Use matched seeds, rules, opponents and swapped CNN seats. Keep independent confirmation seeds; previously inspected seeds are development data. Report uncertainty and limitations; smoke tests do not establish strength.
- Measure attack bursts, preparation cost, inaccessible holes, recovery and setup abandonment alongside match outcomes. Do not add tactic/burst rewards silently.
- Run relevant tests, then `python -B -m unittest discover -s tests -v`. For integration use a bounded CPU smoke in a new temporary output:
  `python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output <temporary-directory>`
- Verify model loading, short resume and legal match playback after relevant changes. State tests actually run and any limitations.

## External visual client

- Jstris adapter is a bounded solo prototype; no public matches, browser internals or network interception. Explicit arming/playback only; stop on focus loss, ambiguous state or emergency key. Observe queue changes, cancel stale input and replan; no automatic restarts or catch-up bursts. Gravity and real-client reliability remain unverified. See docs/jstris_visual.md when working on this componen

# Project instructions

## Goal and current baseline
- Build a strong multiplayer Tetris CNN with purposeful offense, safe recovery and adaptable tactics, not just passive survival.
- Current user-selected baseline: `best_models/combined_prune25_55k_20261208/model.pth`; preserve the 5k pruned champion as an alternative. Verify local paths and manifest before use. Architecture: `combined_pruned_v1`, with inherited classic and Context-Spatial branches.
- Prefer inherited weights, ranked PBT and tactical curricula over expensive scratch training. Prioritize hole prevention, efficient downstacking and consistent offensive setup construction. Named tactics are opt-in curriculum work; preserve unconventional viable strategies and teach safe abandonment.
- Historical experiments and seed usage: [docs/experiment_history.md](docs/experiment_history.md). Read only relevant sections when needed; do not load the entire history by default. Historical instructions to launch or continue experiments are not current authorization. Verify live run status locally.

## Organization
- Root: permanent CLI entry points. `tetris_ai/`: reusable implementation. `scripts/`: disposable experiment runners. Permanent code and tests should not depend on disposable scripts; extract shared helpers before deleting them.
- `best_models/`: protected model archive; `logs/`: local run artifacts; `tests/`: regression tests; `docs/`: methods and experiment history.
- Generalize existing code before adding another hardcoded runner. Keep README and CLI help synchronized. Avoid unnecessary class/module renames because full checkpoints serialize Python objects.

## Model and training safety
- Never overwrite archived weights or hard links, delete user checkpoints, or disturb an active training process without explicit authorization. Use new output directories; verify archive hashes. Inspect filenames/configs before loading large replay states. Load only trusted full checkpoints.
- Preserve legacy loaders, architecture tags, observation versions, `model_config`, optimizer/replay compatibility and model behavior. Reject incompatible resume/copy. Do not silently change rewards, observation semantics, discount, replay, target synchronization or training controls.
- One-step Double DQN: online network selects next legal candidate; target network evaluates it. Do not silently substitute afterstate or multi-step targets.
- Distinguish weights-only restart (step 0, fresh Adam/replay, target=online) from full-state resume. Ranked PBT copies online/target/Adam/replay exactly, preserves recipient streams on exploitation and resets match/logging windows. Align target-sync phase; use matching model configs and frozen opponent pools. Preserve source models and selected champions before scoped cleanup.
- No long training, live-client playback or automatic promotion without explicit request.

## Engine and learning invariants
- Engine: 22 rows, CNN and board health: 20 visible rows. Keep candidate prediction, fast placement and legal movement playback equivalent; retain spin-eligible paths, SRS kicks and hold legality.
- Keep varying rules in observations; generalized profiles and placement clock are not exact client implementations. Preserve garbage delay/caps/blocking, combo/B2B, perfect clears and `generated = cancelled + sent`.
- Long-term policy should be opponent-blind. Legacy v4/v5 include opponent height/pending/rate; do not silently remove them. Bag planning masks these fields, assumes no future opponent moves, resolves known pending packets and replans every placement.
- Recovery shaping: `gamma*Phi(next)-Phi(current)`, visible cells only, terminal potential zero including caps. Do not clip shaping differences. Separate base and recovery rewards; log optimizer metrics only on actual updates. Recovery starts use legal garbage insertion; teacher transitions must be real and teacher disabled in evaluation.
- Full resume restores boards, RNG, packets, timing, opponent pool, replay, optimizer, target, teacher and metric accumulators.

## Evaluation and verification
- Report wins/losses/caps/draws separately; decided win rate = W/(W+L), undefined if no decided games. Keep historical selection score semantics unless explicitly changed.
- Use matched seeds, rules, opponents and swapped CNN seats. Keep independent confirmation seeds; previously inspected seeds are development data. Report uncertainty and limitations; smoke tests do not establish strength.
- Measure attack bursts, preparation cost, inaccessible holes, recovery and setup abandonment alongside match outcomes. Do not add tactic/burst rewards silently.
- Run relevant tests, then `python -B -m unittest discover -s tests -v`. For integration use a bounded CPU smoke in a new temporary output:
  `python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output <temporary-directory>`
- Verify model loading, short resume and legal match playback after relevant changes. State tests actually run and any limitations.

## External visual client
- Jstris adapter is a bounded solo prototype; no public matches, browser internals or network interception. Explicit arming/playback only; stop on focus loss, ambiguous state or emergency key. Observe queue changes, cancel stale input and replan; no automatic restarts or catch-up bursts. Gravity and real-client reliability remain unverified. See docs/jstris_visual.md when working on this component.
