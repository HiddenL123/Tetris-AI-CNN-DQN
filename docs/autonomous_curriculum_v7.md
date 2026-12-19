# V7 autonomous construction pilot

Use existing trusted local banks only. Champion is unchanged. From repository root:

```powershell
python -m scripts.run_curriculum_v7
python -u -B -m scripts.run_curriculum_v7 --execute
```

Three matched arms, anchor weights 0, .5, 1, 2000 attempted updates each, Adam 3e-6, report every 250. Resume using the original options plus --resume; latest completed report is the restart boundary. You may increase the total update budget and select a subset of the original arms. The original plan is immutable and all other training settings and hashes must match. No automatic DQN, promotion or natural dataset collection. For an inexpensive integration smoke test:

```powershell
python -u -B -m scripts.run_curriculum_v7 --execute --anchor-weights 0 --updates 5 --report-every 5 --calibration 2 --eval-n 4 --anchor-count 8 --beam 2 --width 2 --output logs/v7-smoke
```

Sampling: opening 35%, natural roll-ins 30%, raised 20%, donation/triple/original 5% each. Existing natural control training snapshots supply starting states; the model makes 0–3 actual placements before a 4-placement autonomous rollout. No resumed collection, new bank or real client gameplay. Opening draws use the full construction 70% of the time, other families 25%; otherwise start from a certified suffix. Independent family suffix horizons begin at 3 or the family's maximum and progress at 80% development success. No hard shared gate. Evaluation always rolls independently without teacher moves. Full family dev roots are held out from this run's training but may have been in past champion training; existing natural validation roots are not used for training. The 32 ordinary control audit roots are separate from sampled anchors and roll-in roots.

At each update, play a complete autonomous trajectory, then choose one actual state (root or later/off-path). Compare the observed continuation, any exact-prefix certified teacher continuation, and bounded beam continuations. Store best observed safe full-horizon outcome per sampled first action; prefer safe higher APP outcomes by a margin scaled to observed gain. Equivalent results are not penalized. Never rank an unprobed action as negative. An inferior observed rollout is not proof of an inferior action; search is incomplete and may use simulator futures not available to a live policy. Recovery examples after deviation may improve attack or safety without reaching the original APP target; count separately, not as equivalent certificates. No teacher correction during the autonomous rollout. A bounded FIFO of 256 verified pairs supports 20% replay and fills otherwise empty updates. The pool is persisted in the training checkpoint. Successful autonomous continuations can provide positives when contrasted with a demonstrably inferior rollout; an uncontrasted success supplies no ranking gradient. No explicit setup detector or persistent new puzzle bank is created. Early wins/caps/draws with incomplete horizons are excluded from pair comparisons. Many attempts may yield no new pair; log actual optimizer steps, new and replayed pairs. Search is deliberately bounded; may be expensive and miss long constructions.

Safety uses existing endpoint constraints and a fixed horizon, not a proof of optimality or full intermediate safety. No direct reward modifications. Model selection averages development opening success and natural validation success, then APP; keep all reports. No competitive claims before separate frozen Elo evaluation. Controls agreement is policy agreement, not match strength. For deployment, evaluate each selected model with evaluation.run_frozen_elo, and use evaluation.diagnostics.opening_transfer on independent queues. The test split stays sealed.


## Zero-anchor continuation (December 19)

After the 2,000-update comparison, continue the existing zero-anchor arm to 5,000 total attempts:

```powershell
python -u -B -m scripts.run_curriculum_v7 --execute --resume --anchor-weights 0 --updates 5000
```

This restores the last full-state report, including Adam, the replay pool, family horizons and saved random streams. The continuation boundary gets a separate full-state archive; other arms and their comparison entries remain intact. Keep the original weights and paths. To resume an interrupted extension, repeat exactly the extension command. The old plan continues to describe the initial experiment, rather than the extended target.

Prioritize durable autonomous construction acquisition over immediate competitive performance. Temporary Elo or APP regressions alone are not grounds for automatically reverting, stopping, or adding retention. Keep diagnostics and checkpoints, and evaluate retention/generalization and recovery before claiming a permanent skill gain or promoting any weights. This continuation does not change the training objective or launch ordinary DQN.
