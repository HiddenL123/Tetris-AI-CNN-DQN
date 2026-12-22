# Context-Spatial architecture integration — 2026-12-05

## Current entry points

Import `ContextSpatialV2` and `ChampionResidualV2` from
`tetris_ai.context_spatial`. The former standalone package has been removed.
Use `tetris_ai.model.load_multiplayer_weights` to load saved models. The
independent classic reference in `tools/diagnostics/classic_reference.py`
is only used to verify scores. The verifier checks the archive manifest hashes
for `ranked_primary10k` and `ranked_secondary5k` before loading them.

Run the architecture tests and inspect migration options from the repository root.

```powershell
python -B -m unittest discover -s tests -p test_context_spatial.py -v
python -m tools.models.migrate_context_spatial --help
```

Use `--model-config docs/experiments/context_spatial_v2/mask.json` with a
source checkpoint and a fresh destination for a mask-based residual migration.
The migration creates weights only. It leaves replay and optimizer state behind.

## Full standalone follow-up — 2026-12-06

After confirmation did not establish a residual advantage, the user requested the full standalone architecture. `rl.experiments.run_context_standalone` trains the supplied mask+cross-attention configuration from scratch to100k, then a matched classic-onehot scratch control to100k, sequentially and subject to storage checks. It uses `mask_cross.json`: width64/compression16, bounded FiLM, self-attention and auxiliary losses off. No frozen champion underlies the standalone model. The comparison tests the combined architectural changes, not their individual effects. The prior residual's improvement on one source did not prove an architecture effect.

Both arms use seed109100, LR1e-4, standard exploration, replay10k/warmup2k/batch32/train-every4, original teacher/recovery/rewards, mixed heuristic opponents/rules and no frozen self-play. This differs from the mature-policy pilot; the matched scratch control is the relevant architecture reference. Validate every10k on15 balanced-heuristic/profile games at109000–109004,cap300. Evaluate final and distinct validation-best weights on117 games each,110000–110002,cap500,3heuristics+5frozenCNNs/swappedCNNseats. A single training seed is not replicated causal evidence.

Check `logs/context-spatial-full-20261206/status.json`, per-stage logs, `summary.json` and `charts/`. Both architectures passed a12-placement train/resume/evaluation orchestration smoke before launch. Only latest full state per arm is retained; intermediate and best weights are saved. Storage checks stop before another stage if necessary, preserving checkpoints. The archive at `best_models/` retains the previously protected champions and the three chosen pilot full states. No arbitrary cleanup is performed by the training supervisor.

```powershell
python -m tensorboard.main --logdir logs/context-spatial-full-20261206/charts --port 6007
```

Integration and bounded verification are complete. The user subsequently authorized training after testing; `rl/experiments/run_context_pilot.py` implements the first four-arm pilot below. Check `logs/context-spatial-pilot-20261205/status.json` for live state. Standalone and production code share `tetris_ai/context_spatial.py`. The independent classic one-hot reference lives in `tools/diagnostics/classic_reference.py`. These are architecture names, not observation-version changes:

- `context_spatial_v2`: independent contextual spatial CNN.
- `champion_residual_v2`: actual repository `classic_onehot` champion, frozen in evaluation mode, plus a zero-output trainable contextual CNN.

The residual initially produces exactly the champion's Q values. Freezing the champion protects its stored weights, **not the combined policy**: a learned correction can still change actions or destabilize learning. The independent model has fewer parameters than classic but substantially more convolutional computation.

## Implementation and compatibility

`tetris_ai/context_spatial.py` implements configurable width/compression, onehot/flat/mask/hybrid encoding, cross/self attention, bounded FiLM and optional raw auxiliary outputs. Engine geometry supplies canonical masks. Unknown previews and empty hold have separate flags. The external-geometry interface does not add arbitrary-piece gameplay to the engine; residual champions still require standard IDs.

`tetris_ai/model.py` provides a factory and strict configuration metadata. `rl/run_train.py` saves/reconstructs architecture configuration, handles weights-only initialization separately from full resume, and reconstructs dynamic opponents. `tetris_ai/ddqn_agent.py` binds the optimizer to trainable parameters after device placement and guards the `[B,1]` loss/importance-weight shapes. `tetris_ai/frozen_opponents.py`, `dqn_pbt.py` and `ranked_pbt.py` support the new configurations; copying between different architectures/configurations is rejected. Existing PBT supervisor defaults still select their original models: they do not automatically run a V2 population.

`tools/models/migrate_context_spatial.py` creates protected weights-only migrations with source/code hashes. `tools/diagnostics/verify_context_spatial.py` checks real champions, candidates and smokes. `tools/diagnostics/benchmark_context_spatial.py` benchmarks matched real replay. `tests/test_context_spatial.py` adds eight regression tests. This document, three JSON presets, README and AGENTS describe the opt-in workflow.

Legacy architectures and weights retain their loading path. The v4/v5 raw layouts, 20 visible rows, rewards, candidate generation, one-step Double DQN, rules and PPO are unchanged. These legacy champion observations include opponent summaries; this experiment is **not opponent blind**. Auxiliary heads are available for forward inspection, but no auxiliary losses or labels were added.

## Verification results

- Supplied standalone suite: **5 passed, 0 failed, 0 skipped**, with both actual champion checkpoints supplied.
- Complete repository suite after the final changes: **115 passed, 0 failed, 0 skipped**, 58.916 seconds. Includes CPU/CUDA, v4/v5, checkpoint/resume, frozen opponents, PBT compatibility, ragged targets, terminal masks, target synchronization, attention identity/learning, geometry mapping and frozen-base checks.
- Actual legal-state comparison: **5,844 candidates across 48 positions**, three rule profiles, including recovery starts. All three residual presets matched their actual source models on CPU and CUDA with **maximum absolute Q error 0 and zero selected-action disagreements**. The standalone reconstructed legacy model also matched the repository implementation exactly on this sample.
- Seven initial real CUDA smokes: six migrations (two sources × three presets) plus classic control, each 12 placements and two capped 10-placement evaluation games. An additional standalone onehot run completed 12 placements and two capped evaluation games. These are correctness checks, not playing-strength evidence.
- Frozen champion weights remained unchanged after optimization. Original source hashes were checked after verification.
- No regression failures or skipped tests were observed. PowerShell marked the standalone smoke's redirected TensorFlow informational stderr as a native-command error, despite successful checkpoint creation. Subsequent model loading and both evaluation games succeeded; no Python traceback occurred.

Machine-readable artifacts: `logs/context-spatial-v2-integration-20261205/report.json`, `matched_benchmark.json`, `tests.txt`, and per-model `smokes/` folders. Original source paths and SHA-256 hashes are in `report.json`; no original saves were overwritten.

## Performance

RTX 4050 Laptop GPU, two CPU threads. Inference uses 128 real candidate inputs; values below are median throughput across three alternating-order passes after warm-up. Learning uses actual one-step replay, batch 32 and candidate chunks of 256: one warm-up and three measured updates, with matched sampled transitions. GPU memory is peak PyTorch allocated memory for that bounded update workload, not total device/process usage.

| Model | Parameters | CPU candidates/s | GPU candidates/s | GPU updates/s | Peak learning MiB |
|---|---:|---:|---:|---:|---:|
| Classic onehot | 3,492,162 | 6,222 | 78,011 | 24.64 | 122.0 |
| Residual onehot | 4,850,323 | 1,262 | 18,383 | 6.09 | 146.9 |
| Residual mask | 4,882,355 | 1,223 | 17,967 | 5.81 | 147.5 |
| Residual mask + cross | 4,899,251 | 1,091 | 14,877 | 4.54 | 149.1 |
| Standalone onehot | 1,358,161 | 1,629 | 25,377 | 7.43 | 107.0 |

The residual onehot update costs about **4.0×** classic; cross attention raises this to **5.4×**. Frozen-base execution still costs inference, and the correction has its own online/target evaluations. CPU updates were 1.58/s classic versus 0.33/s residual onehot. Smaller parameter count does not imply faster execution.

End-to-end 12-placement smoke throughput ranged from 8.49–17.48 placements/s for residuals versus 30.14 for classic, including startup. These very short runs are dominated by startup/warm-up and cannot predict hours-long training time. Initial short GPU inference timings were also noisy and counterintuitive; use the separately warmed `matched_benchmark.json` numbers above instead. Even the improved benchmark is bounded and subject to laptop power/thermal variation. Benchmark sequentially, plugged in, without training contention before estimating a long run.

## Commands

Run from the project root. Migration refuses to overwrite its destination:

```powershell
python -m tools.models.migrate_context_spatial logs/dqn-ranked-pbt-20261205/slot4/round_10000/model_step10000.pth logs/context-spatial-new/primary_residual.pth --model-config docs/experiments/context_spatial_v2/onehot.json --seed 42
```

Already verified migrations are available under `logs/context-spatial-v2-integration-20261205/primary_10k/` and `secondary_5k/`, each containing `residual_onehot.pth`, `residual_mask.pth`, and `residual_mask_cross.pth`. They are **untrained corrections**, not improved champions.

Example bounded weights-only smoke (fresh Adam/replay, target copied from online, step zero):

```powershell
python -m rl.run_train --init-weights logs/context-spatial-v2-integration-20261205/primary_10k/residual_onehot.pth --init-epsilon 0.05 --learning-rate 3e-6 --steps 12 --warmup 2 --batch-size 2 --train-every 1 --memory 16 --device cpu --threads 1 --output logs/context-spatial-new/smoke
python -m evaluation.run_eval logs/context-spatial-new/smoke/model_final.pth --episodes 2 --max-pieces 100
```

Fresh standalone uses `--architecture context_spatial_v2 --model-config docs/experiments/context_spatial_v2/onehot.json`. Full continuation instead uses `--resume <checkpoint_latest.pt>` and restores optimizer, replay, target, RNG and saved config. Do not combine `--resume` with `--init-weights` or `--learning-rate`; explicit existing branch configuration handles intentional resume changes. Never resume old replay under a changed architecture.

For a matched frozen-opponent warm start, the existing preparation helper now supports both architectures. Preparation alone does not train:

```powershell
python -m rl.pbt.run_ranked_pbt --prepare --warm-weights logs/context-spatial-v2-integration-20261205/primary_10k/residual_onehot.pth --opponents logs/dqn-ranked-pbt-20261205/training_opponents.json --seed 107100 --rate 3e-6 --output logs/context-spatial-pilot/primary_residual/initial
```

This inherits the prior ranked pilot's training configuration and fixed opponent mixture. Use the original primary weights with the same seed/rate for the classic control. The helper creates a full initial state with empty replay and fresh Adam; it does not recover historical optimizer state. Use new output directories and verify available storage before preparing multiple full states.

## Approved first pilot and follow-up proposal

First gate: **four independent arms, 5,000 new placements each**, sequentially on GPU:

| Source | Control | Experimental branch |
|---|---|---|
| Primary: slot4 / 10k | Classic weights-only warm start | Residual onehot, no attention |
| Secondary: slot2 / 5k | Classic weights-only warm start | Residual onehot, no attention |

One matched training seed initially (proposed 107100), same fresh optimizer/replay treatment for all four. This is an inexpensive rejection screen, not replicated evidence of superiority. If promising, repeat with an independent training seed before a longer commitment. Both protected sources remain untouched. No PBT exploitation during this architecture comparison, because copying would mix its effects with the architecture change.

Shared settings: LR `3e-6`, epsilon `.05`, warm-up 2,000, replay 10,000, batch 32, train every four placements, target synchronization every 1,000 placements, gamma `.99`, existing recovery/teacher probabilities `.3/.25`, teacher steps 32, mixed profiles/rules/heuristics, max 1,000 placements, 1 pps, 25% fixed CNN opponents from the existing ranked-pilot pool. Same reward/potential definitions. Width 64, compression 16, FiLM bound .1; no self attention or auxiliary losses.

At 0/2,500/5,000 placements, use the same 33-game selection panel, cap 300 (all profiles, three heuristics and four frozen CNNs, CNN seats swapped). Production selection seed is107010; the smoke uses107000. Keep confirmation seeds108000–108002 separate, cap500, including V5 final excluded from training. Confirmation is reserved for review, not queued. Report W/L/caps, wins/(wins+losses), attack efficiency, raw counts and uncertainty, separating seed-level variation from correlated games.

The runner prepares a fixed ordinary/recovery behavioral panel before training and probes every500 placements for action disagreement, tie-aware candidate-rank correlation, top-two margins, online/target gaps, source-Q difference and aggregate parameter change. Replay insertion ages are reported separately. Curated unusual-cavity/setup labels and explicit champion-disagreement sampling remain follow-up work. Neither rolling episode logs nor500-placement probes can localize a collapse to a few updates. Disagreements are not automatically mistakes.

For an operational collapse flag, predeclare a fall of at least 20 percentage points from the best preceding selection-panel decided win rate, persisting for two panel checks, with at least 10 decided games per check. Otherwise report it as inconclusive. This is a diagnostic flag, not a statistical proof; report drawdown and the raw paired outcomes regardless. The short first gate may be insufficient to observe persistent collapse. Inspect preparation, recovery, cancellation and cavity resolution in unseen replays; hole count alone does not distinguish a setup from an error. Report peak AND mean checkpoint outcomes, rather than only the selected peak.

If the residual gate is tolerable in runtime and behavior, test mask/no-attention and then mask+cross with the same sources, initialization and budget. A separate classic-versus-standalone scratch comparison is needed to assess whether the new architecture can learn a better model without the frozen-base cost. Self attention, larger widths, auxiliary losses, distillation and other algorithm changes remain separate follow-ups.

No playing-strength gain, improved stability, arbitrary-piece gameplay, ONNX compatibility or human-level strategy is established by integration tests.

## Authorized pilot execution

The user approved training after testing. Run `python -u -m rl.experiments.run_context_pilot --output logs/context-spatial-pilot-20261205` once, using a new output directory. The runner executes four independent 5k-placement arms sequentially, saving weights/probing every500 placements and retaining the latest full state per arm. Exact full-state resumes between segments preserve training RNG and target-sync phase. No rewards or learner update rules are changed.

The runner prepares 24 ordinary/recovery positions per source and records action disagreement, tie-aware rank correlation, margins, online/target gaps, source-Q difference and parameter L2 change. These are 500-placement aggregate changes, not per-update collapse localization. Replay age reports insertion ages in the rolling buffer, not PER-sampled ages. Curated setup/cavity labels remain future work. Frozen residual base preservation is asserted at each probe.

Selection runs after each arm on its preserved 0/2500/5000 snapshots, 33 games each, cap300. Production selection uses **107010**; the orchestration smoke uses107000 at a two-placement cap, so107000 is inspected. Confirmation108000–108002 remains reserved and is not automatically run. The smoke covers both sources and both architectures with12 placements/arm. Match panels are separate processes and do not consume training RNG. Review `summary.json` and per-arm `probe_*.json`; selection metrics also appear in TensorBoard.

```powershell
python -m tensorboard.main --logdir logs/context-spatial-pilot-20261205/charts --port 6007
```

Only one full replay/optimizer checkpoint per arm is retained, with smaller intermediate weights. The runner stops before a new stage if free space falls below1.5GiB, preserving current artifacts. It does not delete old models. On interruption, inspect status and resume the saved arm state explicitly; do not relaunch the supervisor into an existing directory.
