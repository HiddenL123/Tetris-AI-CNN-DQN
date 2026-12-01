# Project instructions

The deliverable is a CNN that plays multiplayer Tetris robustly across configurable rules through legal placements, rotations and hold. Prioritize environment correctness and reproducible learning over larger networks. Real-time human motor/reaction constraints are not currently modeled.

## Competitive objective and scope

- The long-term goal is engaging competitive play with planning, setup selection, timing and adaptation approaching a top human player. Beating a human through conservative endurance alone does not satisfy the project goal. Treat top-player strength and human-like behavior as aspirations requiring separate evidence, not capabilities established by heuristic-opponent results.
- Favor purposeful offense: accept quiet preparation turns when they enable valuable concentrated attacks and follow-up pressure. Average damage per minute or damage per piece alone does not capture this objective. The model should learn when a longer setup is worth its preparation time and risk.
- Preserve situational defense. In critical positions, cancellation, recovery and survival may take priority over attack preparation; the model should be able to abandon an unsafe setup. Do not encourage suicidal aggression through damage-only rewards.
- Establish a competent baseline before explicitly teaching advanced tactics. Competence includes efficient attacks, sound defensive decisions, recovery and consistency across queues, rules and opponents, as well as survival.
- Named setups such as DT and four-wide combos, requested T-spins, and toggles for temporary objectives are future work. Do not implement them as part of baseline improvements without a new user request. Retain the CNN as the intended model family; its spatial representation can support later skill learning.

## Evaluating strategic progress

- Use complementary evidence: match results against varied opponents, decision tests involving attack versus defense or setup abandonment, and review of unseen gameplay. Strong-player demonstrations or review would be needed to assess resemblance to top-player decisions.
- Report wins, losses and caps separately, alongside attack efficiency and failure patterns. Short games can be quick wins; long games can be passive survival. Do not equate game length alone with skill.
- Treat burst metrics as exploratory diagnostics first. Inspect outgoing damage over multiple window lengths together with preceding preparation, survival cost and opponent outcomes. Do not introduce an arbitrary burst bonus or claim one metric reliably measures strategic quality without validation.
- At fixed placement speed, damage per minute is a rescaling of damage per piece. The approximate simulator clock does not establish human execution speed, real-time timing skill or exact TETR.IO behavior.
- Keep evaluation separate from reward design. Investigate delayed credit assignment and the effective planning horizon before assuming a larger immediate attack reward will teach multi-piece setups.
- Preserve controlled comparisons. Finish the v4/v5 baseline comparison before choosing a v6 change based on observed weaknesses; isolate major changes such as imitation, replay sampling, retention, exploration or architecture rather than bundling them. Brainstormed changes are proposals, not implemented features.
- V4 has completed training and is a preserved benchmark. V5 training was resumed at the user's request. Check live process/log state before reporting progress or changing a run; do not infer current status from this document.
- Seeds 30000-30004 have already been inspected for v4 across the three profiles against the balanced opponent. They can support matched comparisons, but are no longer untouched final-test seeds. Keep a separate unused set for final assessment.

## Layout
- `tetris_ai/`: game, search, CNN, agents, replay and logging; `rules.py` defines generalized training profiles and `multiplayer.py` simulates two-board matches.
- `run_train.py`: training and full-state checkpoint resumption.
- `run_eval.py`: fixed-seed, capped evaluation with realistic movement playback.
- `run_interactive.py`: keyboard play.
- `tests/`: correctness regressions.
- `scripts/`: diagnostics.
- `archive/`: historical reference material, not current benchmarks.
- `logs/`: local CNN weights, training checkpoints and TensorBoard events; ignored by Git.

## Working rules
- Preserve compatible checkpoints and user changes. Delete incompatible saves only when the user explicitly requests it. Never bulk-load model or replay files for exploration; inspect names first and use guided samples.
- Never launch a multi-million-step training run as a validation step. Use short CPU smoke runs in temporary directories.
- Keep fast placement, movement playback, predicted boards and rewards consistent. Test rotation kicks, hold, terminal states and line clears after environment changes.
- The CNN scores candidate placements including their immediate reward. Replay uses one-step Double DQN: online selection among next candidates, target-network evaluation. Do not silently switch to afterstate value targets or multi-step off-policy replay.
- Changes to board encoding, reward semantics or model architecture require explicit checkpoint compatibility handling. Legacy checkpoints are historical artifacts, not resumable version-4 recovery-trained state.
- Do not claim improved playing strength from a smoke test. Compare multiple fixed seeds and report capped games separately.
- Full training checkpoint loading uses Python objects; load only trusted local checkpoints.

## Verification
`python -B -m unittest discover -s tests -v`

`python run_train.py --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output <temporary-directory>`

`python run_eval.py <new-model.pth> --episodes 2 --max-pieces 100`

Keep README commands and CLI help synchronized with implementation.

- Keep the engine at 22 rows but expose only the 20 visible rows to the CNN. Board-summary features must not reveal hidden occupancy.

## Multiplayer invariants
- Preserve 20 visible rows for the CNN; opponent height summaries also exclude hidden rows.
- Keep all varying rules in the observation. Profiles are generalized configurations, not exact branded-client implementations.
- Maintain `generated = cancelled + sent` for resolved attacks; never reward cancelled lines again as outgoing damage.
- Arrival delays, insertion caps, clear-based blocking, combo resets, back-to-back preservation and perfect clears need regression tests.
- Keep distinct spin-eligible move paths. Identical final boards do not imply identical attacks.
- Capped matches are not wins. Report each rules/opponent combination separately.
- Restore both boards, RNG, pending packets, timing, active opponent and snapshot pool on resume.
- Placement-clock timing is approximate. Do not claim frame-level client compatibility or human-like reaction limits.
- Do not replace multiplayer rewards with single-player score without explicit task justification.

## Recovery learning
- Preserve version-3 weights for baseline evaluation. Do not resume their replay under version-4 shaping.
- Compute recoverability from visible cells only; append the current weighted potential to version-4 observations.
- Shape with `gamma * Phi(next) - Phi(current)` using the same discount as the agent. Set terminal potential to zero, including explicit match caps. Do not clip individual shaping differences and break the telescoping property.
- Keep the base multiplayer reward and report it separately from recovery shaping.
- Log optimizer metrics only for actual updates; average between reporting intervals. Log base Q as shaped Q plus current weighted potential.
- Recovery starts must use legal garbage insertion. Teacher behavior must produce actual replay transitions and must be disabled during evaluation.
- Checkpoint pending metric accumulators and teacher state. Compare unassisted evaluation, not guided training episodes, when claiming improvement.

## Controlled experiments and performance

- The current ablation disables frozen-model self-play while retaining the prior mixed heuristics, rules, teacher/recovery settings and architecture. Start a fresh run; resumption restores the original experiment controls.
- Periodic validation uses seeds 20000–20004. Reserve other seeds (for example 30000–30019) for final testing after checkpoint selection. Never count caps as wins or infer strength from guided episodes.
- Evaluation during training must preserve RNG state, model mode and the live match. Preserve validation selection history when resuming.
- Keep batched Double DQN targets equivalent to per-transition online selection/frozen-target evaluation, with bounded inference memory. Test terminal masks and ragged/chunk boundary cases after changes.
- Profile before adding compiled dependencies. Use `python -m scripts.benchmark_training --device cuda` for the bounded target benchmark; report component timings separately from whole-run throughput.
- Use `python -m scripts.benchmark_pipeline --device cuda --steps 512` for a bounded combined workload; `--legacy-search` selects the frozen pre-optimization search oracle and `--profile` records CPU call costs. Benchmark sequentially without competing training jobs and distinguish these timings from full-run wall time.
- Search optimizations must preserve ordered candidates, exact movement sequences, spin eligibility, depth limits, observations and RNG state. Collision tables are scoped to one search; direct board edits must not leave stale validity data. Keep the frozen search oracle in `tests/reference_search.py` independent of the optimized BFS.
- The optional C++ module `tetris_ai/native/search.cpp` only enumerates legal paths/collisions. Keep game rules, rewards, observations and learning in Python. `native_search.py` defaults to auto with a Python fallback; training/evaluation accept `--search-backend python|native|auto`. Native library filenames include the C++ source hash; rebuild after source edits and test both backends before enabling changes.
- Build native search with `python -m scripts.build_native_search`; a workspace-local compiler may be installed with `python -m pip install --target .build-tools ziglang==0.13.0`. Keep toolchains and binaries out of Git. Do not treat missing native dependencies as a reason to block ordinary Python training.

## Opt-in observation version 5

- Fresh training defaults to version 4; version 5 is an explicit experiment via `--observation-version 5`. Preserve the completed v4 benchmark, the v5 experiment and existing saves.
- V5 inserts 12 projected chain/garbage features before the final potential (64 scalars). Keep the v4 prefix, visible board, shaping and action semantics unchanged. V3/v4 evaluation remains supported.
- Match immediate garbage previews to actual lock time: the learner advances the match clock; an opponent locks at the current clock. Test cancellation, blocking, caps and hold against real execution.
- Later due horizons summarize only existing packets after cancellation; they cannot predict future opponents or future actions. Do not claim complete observability or stronger play from these tests.
- Save the actual model observation version and reject cross-version replay resumption. Resume must reconstruct online, target and frozen opponents with the saved input width.
