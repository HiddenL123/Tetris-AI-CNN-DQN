# Ranked PBT from Context-Spatial150k

## Standard six-learner continuation to200k (2026-12-07)

User authorized returning to the standard population after a separate two-model run reached180k. `--continue-200k` ranks three compatible sources on a fresh33-game selection panel: both180k endpoints, plus the distinct160k slot5 lineage (earlier archived rank3). The two180k models descend from the same170k winner; the older donor adds an alternative lineage. All three weights match their full states and share architecture, learning controls and frozen-opponent hashes.

Initial and subsequent allocation is3/2/1 from the current top3, with rates3e-6/1e-5/3e-5. Four5k rounds end185k/190k/195k/200k,120k new placements across six learners. The160k donor's population counter is rebased to180k only at an aligned target-sync phase; Adam age/replay are retained, and no20k additional learning is implied. Initial streams115201–115206 are diversified; later copies retain recipient streams. Rewards, mature epsilon.05 and the25% frozen-CNN/75% heuristic mixture remain unchanged.

Selection uses115000,33 games,cap300. Confirmation uses115100–115101,78games per distinct source/final archived candidate,cap500. All sources and top3 are preserved; final candidates are added to `best_models` without replacing earlier champions. This remains a selected single population, not replicated architecture evidence.

```powershell
python -u -m scripts.run_context_ranked_pbt --continue-200k --output logs/context-ranked-pbt-200k-20261207
python -m tensorboard.main --logdir logs/context-ranked-pbt-200k-20261207/charts --port 6007
```

Preflight checks include real source weight/full-state correspondence, architecture/opponent/control compatibility,13 targeted regression tests, and a12-placement CUDA branch smoke from the actual180k source. Cleanup preserves archived models and results; old models actively open in viewers are excluded. See status, per-stage logs, round summaries and final summary in the new output directory.

User authorized continuation of the standalone mask+cross-attention model through ranked PBT. `scripts/run_context_ranked_pbt.py` starts from the full150k state in `logs/context-spatial-continue150k-20261206/training/`; the original is also protected in `best_models/context_spatial_150k_source/`.

Six learners start with identical online/target weights, Adam moments and replay, but independent seeds113201–113206. Two learners each use3e-6,1e-5,3e-5. Initial matches/random streams reset intentionally for diversity; this is a full-learning-state branch, not an exact continuation of the same live game. Epsilon stays.05, equivalent to the original schedule after100k. Observation/architecture/reward/replay controls are preserved.

Two rounds end at155k and160k:60k new placements across six learners. After round1, rank candidates including the protected source by wins, fewer losses, then attack/piece. Keep the top3 distinct tensor snapshots, independent of serialization filename. They supply3/2/1 descendants, including one unchanged-rate descendant per champion. Copy online,target,Adam and replay exactly; retain recipient streams and reset match/logging window. Older archived donors are rebased only at aligned1000-placement target-sync phases. Source150k remains protected even if outside the top3.

Training changes from heuristic-only to the established mixture:75% mixed heuristics,25% fixed CNNs. Opponents are retained primary-classic, primary-residual, secondary-classic and originalV4-final. They are pinned under the new run's `opponents/`. V5-final is excluded from training and added to confirmation. Opponent architectures can differ; learning-state donors must share the standalone model's exact architecture/config.

Selection:33 games, seed112000,cap300,three profiles,three heuristics plus four CNNs with swapped CNN seats. Confirmation:78 games per distinct source/final archived candidate,112100–112101,cap500,addsV5-final. These seeds become inspected once used. Report W/L/caps and wins/(wins+losses); small panels and one population do not establish a general PBT or architecture effect. Lower learning rates and opponent mixture also change, so this is not an isolated copying ablation.

```powershell
python -u -m scripts.run_context_ranked_pbt --output logs/context-ranked-pbt-20261206
python -m tensorboard.main --logdir logs/context-ranked-pbt-20261206/charts --port 6007
```

Use a new output directory. Check `status.json`, `top_three.json`, `round_*.json` and final `summary.json`. The GPU runs one learner/evaluation at a time. Final top3 candidates are added to `best_models/` with full states and selection/confirmation provenance, without replacing existing champions.

Archives use hard links; atomic checkpoint replacement and unlinking owned obsolete states preserve archived data. The runner prunes only its own obsolete full states after archiving. It requires12GiB at startup and checks for2GiB before each child stage. It never deletes source checkpoints or previous runs.

Verification: existing ranked-PBT/DQN-PBT/archive regressions, plus the launching-shell cleanup guard and semantic tensor-dedup check. A bounded orchestration smoke uses a12-transition fixture, a synthetic150k sync boundary, six branches of4 actual placements, and cap2 panels. It does not train150k placements or establish strength. A separate second-generation-copy check uses the standalone mask/cross fixture at synthetic aligned boundaries to verify exact online,target,Adam,replay/config transfer and recipient Torch RNG retention. Production preserves the genuine150k step and replay.

The first smoke confirmation encountered a Windows access-denied error replacing a progress JSON. `write_json` now retries transient permission failures up to six attempts with bounded backoff while preserving atomic publication; persistent errors still raise. Regression tests cover both paths. The affected confirmation stages were rerun successfully; the original failure remains recorded as `recovered_error` in smoke status. This change affects progress-file robustness, not model learning.

Final prelaunch verification: complete repository suite **121 passed**, no failures/skips (100.016s); six smoke learners each completed4 placements, selection/archive/confirmation completed after the file-lock recovery. Disposable smoke model artifacts were cleaned under the authorized policy; results, audits and failure/recovery records remain. Production status is recorded separately under `logs/context-ranked-pbt-20261206/`.
