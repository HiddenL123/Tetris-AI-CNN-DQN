# Champion tactical continuation (Opens Recovery 20k)

Start from `best_models/opens_recovery_20000/model.pth`, not the earlier B42
or opening checkpoint. Use the existing certified opening/advanced bank.
This is a weights-only continuation with fresh Adam and frozen ordinary-play
targets from the champion. It changes neither architecture nor live client.

## Run

From the repository root, check that the bank is complete and run the CPU tests:

```powershell
python -m unittest tests.test_guided_curriculum
python -m curriculum.external.run_external_curriculum status --bank datasets/opens-20261217
```

The documented full bank has 2,744 training roots. Check actual counts and
adjust train-n if needed. All guided families must be represented.

```powershell
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/opens-20261217 --weights best_models/opens_recovery_20000/model.pth --output logs/opens20k-tactical-hard --train-n 2744 --eval-n 100 --updates 5000 --report-every 500 --rate 1e-6 --batch 8 --root-probability 0.5 --retention 0 --selection-priority safe --device cuda --threads 1 --cache 8 --guided-controls datasets/natural-v6 --anchor-count 1024 --anchor-weight 5 --hard-demo-pool 3 --hard-demo-slots 2
```

Add --resume to the exact same command after a saved report to restore Adam
and RNG state. Extend --updates to 15000 only after independent validation.
Use a separate output for a matched uniform-sampling control (pool 1).
No checkpoints are promoted automatically. The parent remains unchanged.

Each update still uses eight certified tactical positions (four roots,
two intermediate positions, two finishes; one Triple finish guaranteed),
plus four ordinary gameplay anchors. Some unavailable intermediate
positions fall back to roots as before. With the new opt-in mining,
two root slots each sample three proposals from their assigned family.
The current policy ranks the proposals by positive margin violation, then
trains on the hardest. Other slots are random; family/finish proportions
and the frozen Q preservation objective are unchanged. This is not proof
that uncertified alternative actions are wrong. The additional forward
passes increase runtime. Logs record hard-root slots and violations.
Existing runs with pool 1 retain the original sampling and resume settings.

## Evaluation before promotion

Use the same seeds and frozen opponent panel as the baseline. Compare the
parent and 2.5k/5k checkpoints on held-out opening orders and on novel
donation and Triple variants. The ordinary V6 report uses natural TSD
validation, not independent advanced setup validation.

```powershell
python -u -B -m evaluation.diagnostics.opening_transfer --bank datasets/opens-20261217 --count 80 --models best_models/opens_recovery_20000/model.pth logs/opens20k-tactical-hard/model_update2500.pth logs/opens20k-tactical-hard/model_update5000.pth --output logs/opens20k-tactical-hard/opening-transfer.json
python -u -B -m evaluation.diagnostics.advanced_transfer --pilot datasets/opens-20261217 --source datasets/backward-certified-20261213 --count 56 --models best_models/opens_recovery_20000/model.pth logs/opens20k-tactical-hard/model_update2500.pth logs/opens20k-tactical-hard/model_update5000.pth --output logs/opens20k-tactical-hard/advanced-transfer.json
python -u -B -m evaluation.run_frozen_elo best_models/opens_recovery_20000/model.pth --device cuda --threads 1 --seeds 2 --output logs/opens20k-tactical-hard/elo-parent
python -u -B -m evaluation.run_frozen_elo logs/opens20k-tactical-hard/model_update5000.pth --device cuda --threads 1 --seeds 2 --output logs/opens20k-tactical-hard/elo-5000
```

Check generated and sent APP separately, full spin frequency, B2B, survival,
peak holes and paired competitive results. Keep the champion if tactical
improvement fails to transfer or competitive performance deteriorates.
Use the 40-Elo historical tolerance only as a screening flag, not a
statistically definitive acceptance threshold. Evaluate other saved
checkpoints if 5k is not the strongest held-out candidate.

Scope: existing certified single-goal TSDs, elevated setups, donations,
TSTs, and first-bag TSD construction. Continuous TSD, DT Cannon, STSD and
other multi-spin chains require new verified multi-goal trajectories; they
are not implemented by this continuation. The default Jstris pilot remains hard-drop-only; see the optional soft-drop pilot below. Full simulator evaluation remains the primary tactical benchmark.


## Complete-trajectory curriculum (recommended continuation)

Use a fresh output path, `logs/opens20k-tactical-trajectories`, and append
`--trajectory-mode` to the above training command. This replaces isolated
node sampling with complete, ordered, certified paths of arbitrary length.
Each update selects a family uniformly, a root within the family and a
certified path; optional hard mining selects among root proposals. It evaluates
every legal action at each prefix, then follows the certified teacher state
even when the model's highest-ranked move is wrong. This is teacher forcing,
not an autonomous rollout; the all-known metric is conditional on teacher
prefixes. Each prefix contributes equally to the trajectory mean loss, and
four frozen champion anchors preserve ordinary play. Backward per prefix
keeps memory bounded. The report counts attempts, certified choices and
corrections at every depth and family. Autonomous validation remains separate.

New banks can introduce arbitrary category names without changing the sampler.
Existing banks certify one terminal TSD or TST; a multi-spin chain must first
be legally certified and exported as a complete replay tree. This change
does not invent new setup data. Use a new output because the resume settings
pin the sampling mode. An update now covers one full path rather than eight
independent decisions; the two update counts are not directly comparable.


## Jstris soft-drop pilot

The optional `--allow-soft-drop` flag enables unrestricted simulator search
for the local Jstris pilot, including the initial decision, post-hold
decision and movement replans. Existing calibration files default to the
Down arrow for soft drop; set `--soft-drop-key S` (or the actual binding)
if different. The key must be distinct from the other controls. Use a
finite soft-drop speed and verify the binding in a permitted local game.
Instant soft drop can skip the intermediate row needed by a tuck.
Every tap retains the existing foreground/stop checks. An observed
multi-row fall consumes only the corresponding consecutive down commands;
a missed tap is retried within a strict bound. The client replays the
remaining path to verify the predicted board and spin/attack before
locking, or stops/replans on disagreement. Queue advance cancels stale
inputs. This is an experimental feature, not a Windows-tested guarantee
of every SRS kick, lock-delay behavior or spin-scoring rule.

```powershell
python -m unittest discover -s tests -p "test_visual_client.py"
python -m external_clients.jstris_visual --gui --model best_models/opens_recovery_20000/model.pth --inference-device cuda --capture-backend mss-region --debug-events-only --pause-passive-preview --allow-soft-drop
```

Start at low PPS with debug enabled. Compare verified placements, actual
spin/attack statistics, soft_drop_taps, soft_drop_rows_consumed,
soft_drop_retries, and model_replans. Remove the opt-in flag for the
previous hard-drop-only fallback. No public-room use.
