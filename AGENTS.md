# Project instructions

## Goal and current baseline
- December 19: V7 zero-anchor continuation is authorized from its existing 2,000-update full state to 5,000 total attempts. Preserve Adam, replay, horizons and other comparison arms. Prioritize durable autonomous skill acquisition; temporary competitive or tactical performance drops may be acceptable and are not alone a reason to stop, revert, increase retention, or promote a checkpoint. Monitor recovery, safety and independent generalization; validate durability before claiming permanent acquisition. See [V7](docs/autonomous_curriculum_v7.md). No automatic subsequent training phase.
- December 18 current tactical comparison: start all arms from `best_models/opens_recovery_20000/model.pth` with fresh Adam; see [the matched APP experiment](docs/app_curriculum_comparison.md). Earlier acquisition continuation instructions below are historical, not authorization to restart them. Preserve all prior models and banks.
- December 14: full-state continuation of `logs/external-training-20261213/run01/` is authorized to 25,000 total external-curriculum updates (retention 0, unchanged objective/sampling). Report every 500 updates; select by natural success, then safety, then certified first action. See `extended_evaluation_plan.json` in that run for post-training-only diagnostics. Do not start a subsequent training phase automatically.
- Current acquisition priority (December 13): external puzzles/backwards demonstrations only. Natural collection was explicitly stopped; never automatically resume it or use it as a fallback. No natural training, RL or PBT is authorized by the acquisition task. Preserve the natural bank and its evaluation splits.
- Build a strong multiplayer Tetris CNN with purposeful offense, safe recovery and adaptable tactics, not just passive survival.
- Primary curriculum architecture: classic CNN, starting from `best_models/curriculum_v3_10000/model.pth`. Established competitive reference: `best_models/s1_round_20000/model.pth` (historical ladder approximately 1351 Elo). Keep standalone ContextSpatial available for comparison. Preserve the earlier combined-pruned 55k baseline and 5k alternative; do not promote or replace archived models. Verify paths and manifests before use.
- Prefer inherited weights, ranked PBT and tactical curricula over expensive scratch training. Prioritize hole prevention, efficient downstacking and consistent offensive setup construction. Named tactics are opt-in curriculum work; preserve unconventional viable strategies and teach safe abandonment.
- Historical experiments and seed usage: [docs/experiment_history.md](docs/experiment_history.md). Read only relevant sections when needed; do not load the entire history by default. Historical instructions to launch or continue experiments are not current authorization. Verify live run status locally.

## Organization
- `tetris_ai/`: shared engine, models, agents, search, replay, ratings and reusable training code. Avoid substantial internal reorganization.
- `curriculum/`: V6 collection/training; `acquisition/`, `distillation/`, `diagnostics/`, `external/` and preserved V1-V5 in `legacy/`. Legacy versions remain dependencies, not deletion candidates.
- `rl/`: DQN/PPO entry points; `pbt/`: population training; `experiments/`: architecture, pruning and opponent experiments.
- `evaluation/`: training-method-independent ladder, tournaments, viewer and gameplay; `diagnostics/`: board/stacking diagnostics. `tools/`: conversion, archiving, native build and performance utilities.
- Run workflows from the repository root with `python -m <package.module>`; data/output paths remain repository-relative. Keep all launchers under `scripts/`; `tetris_external_curriculum/` retains its thin compatibility wrappers. New imports must use canonical packages. Project package initialization registers exact historical root aliases via `tetris_ai._legacy_imports`; for standalone trusted pickle inspection import `tetris_ai` first. Do not recreate root launchers or duplicate implementations.
- Start with Git status and directory listings, then targeted searches. Do not read every source file or reconstruct history from logs. Never load checkpoints, dataset shards, generated JSON, third-party trees or build outputs merely to understand repository structure. Read only relevant documentation sections.
- Preserve `datasets/`, `best_models/`, `benchmarks/`, `ratings/`, `logs/` and `external/` artifacts in place. See `docs/curriculum.md` for the current pipeline and limitations.
- `best_models/`: protected model archive; `logs/`: local training/evaluation artifacts; `client_data/`: ignored external-client calibration, recordings and diagnostics; `tests/`: regression tests; `docs/`: methods and experiment history.
- Generalize existing code before adding another hardcoded runner. Keep README and CLI help synchronized. Avoid unnecessary class/module renames because full checkpoints serialize Python objects.

## Model and training safety
- Mature-model experiments default to Adam 1e-6 with a hard ceiling of 3e-6, including restored rates. Preserve legacy experiments and fail clearly on conflicts. The [elite offense pilot](docs/elite_offense.md) is preparation only until manually authorized.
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
- For future runs, skip curriculum retention unless studying memory retention or explicitly requested. Combine frozen Elo and panel evaluation by sharing matches with identical weights, seeds, rules, caps and seats. Keep the frozen rating roster fixed and preserve saved protocols on resume.
- For quick training validation use the frozen CNNs in `best_models/training_opponents.json` across all three profiles and both seats. Preserve saved protocols on full resume. Keep final Elo and independent confirmation separate.
- Report wins/losses/caps/draws separately; decided win rate = W/(W+L), undefined if no decided games. Keep historical selection score semantics unless explicitly changed.
- Use matched seeds, rules, opponents and swapped CNN seats. Keep independent confirmation seeds; previously inspected seeds are development data. Report uncertainty and limitations; smoke tests do not establish strength.
- Measure attack bursts, preparation cost, inaccessible holes, recovery and setup abandonment alongside match outcomes. Do not add tactic/burst rewards silently.
- Run tests relevant to the change. For source-only migrations, targeted tests, compilation, imports and CLI help can suffice; do not launch training or collection just to verify layout. For engine/training changes, also run `python -B -m unittest discover -s tests -v`. When integration training is authorized, use a bounded CPU smoke in a new temporary output:
  `python -m rl.run_train --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output <temporary-directory>`
- Verify model loading, short resume and legal match playback after relevant changes. State tests actually run and any limitations.

## External visual client
- Jstris adapter is a bounded solo prototype; no public matches, browser internals or network interception. Explicit arming/playback only; stop on focus loss, ambiguous state or emergency key. Observe queue changes, cancel stale input and replan; no automatic restarts or catch-up bursts. Gravity and real-client reliability remain unverified. See docs/jstris_visual.md when working on this component.
