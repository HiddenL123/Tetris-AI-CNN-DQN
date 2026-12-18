# Flexible APP curriculum restart

Start from the original Opens Recovery 20k champion, not the 5k trajectory
experiment. Reuse the completed opens-20261217 bank; no additional dataset
download or bank mutation is needed. The documented bank has 2744 roots.

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_flexible_curriculum.py"
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/opens-20261217 --weights best_models/opens_recovery_20000/model.pth --output logs/opens20k-flexible-app --train-n 2744 --eval-n 100 --updates 1000 --report-every 250 --rate 1e-6 --device cuda --threads 1 --cache 8 --guided-controls datasets/natural-v6 --anchor-count 1024 --anchor-weight 5 --flexible-app --app-tolerance 0.05 --flex-probes 2 --flex-calibration 20 --unknown-weight 2
```

Smoke-test 1000 updates before extending. To extend to 5000, repeat exactly
with --resume and --updates 5000. Do not combine with --trajectory-mode or
--hard-demo-pool 3. The original bank and checkpoints are unchanged.

At each update replay one certified demonstration from its original root.
The reference is the cumulative generated attack increment divided by the
complete path length. At a disagreement, test the learner's best move followed
by its own greedy continuation for the remaining locks. Accept it if the
full original horizon is completed, generated APP is within 0.05 of the
original reference or better, and the endpoint passes the existing board
safety check relative to the original demonstration and root. Follow the
accepted route for subsequent supervision. The reference never ratchets
down. An early win is not accepted by this fixed-length criterion.
At most two disagreement probes per update by default. A failed probe is
not proof the move is impossible. Unverified scores are not directly
suppressed by the promotion gradient; relative score preservation is
applied to them separately. Parameter sharing can still change unknown
scores. Four frozen champion control samples are trained per update.

Relative prefix weights: first 3, intermediate 2, finish 0.25 (normalized
per trajectory). No architecture change or auxiliary head. Only the
existing single-terminal-spin demonstrations are provided initially;
equivalent continuations can include other attack types. Alternatives are
discovered during training, not saved as a persistent expanded bank.

Each family reserves a fixed calibration subset (up to 20 roots, at most
one fifth of that family) from the previous training bank, and samples the
remaining roots with weight 0.25 + (1 - calibration safe APP success).
Calibration is not independent validation, since the champion may have
seen these roots. The natural validation sample remains unchanged and
also receives autonomous fixed-horizon APP evaluation. Failed early
rollouts are penalized by the planned horizon in actual_app.
Named-spin success remains a separate diagnostic. Checkpoint selection
is safe APP completion on natural validation, then natural safe named-spin
success, then actual generated APP. The report also measures direct
agreement with frozen champion on validation controls. No auto-promotion.

Inspect history.json / checkpoint_references.json (best_app) and compare
the parent and shortlisted checkpoints on the independent setup and frozen
competitive diagnostics from champion_tactical_continuation.md.
Do not interpret high accepted_path_attack as autonomous performance:
teacher corrections contribute to that metric. Use flexible.validation
and flexible.families actual_app instead. Reusing a small validation set
for selection is not a final test.

Runtime is expected to be slower than cached node training: simulator
replay and alternative rollouts are required. No local GPU execution
or full integration test has been performed during authoring.
