# Tactical curriculum pipeline

Run commands from the repository root. `curriculum/run_curriculum_v6.py` is the
current collector/trainer; V1-V5 remain in `curriculum/legacy/` because later
versions import their certification, scoring and evaluation helpers. Acquisition
probes, distillation and spatial diagnostics have separate subpackages.

## Advanced construction pilot

Run `python -m curriculum.external.advanced --help` for the offline builder.
It uses only the external training split as a source of demonstrations. The
independent external bank and natural evaluation boards are used for exclusion.
Use a new destination, or repeat the same builder command to resume. Wait for
`complete.json` before starting the trainer.

```powershell
python -B -m curriculum.external.advanced --output datasets/advanced-20261217
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/advanced-20261217 --weights logs/elite-offense-01/B/seed_42/model_step15000.pth --output logs/advanced-20261217/B42 --train-n 640 --eval-n 100 --updates 2500 --report-every 500 --rate 1e-6 --batch 8 --root-probability 0.5 --retention 0 --selection-priority success --device cuda --threads 1 --cache 48
```

The default mixture has 128 original Doubles, 384 raised Doubles, 32 variants
of existing donation diagrams and 96 synthetic right-facing Triples with an
L overhang. Variants may require empty hold. All queues are synthetic. The
generator inserts garbage before play and checks legal locks, intermediate
board health, the target spin, teacher performance and endpoint safety. Each
new training shard records the source family, parent, garbage and hold settings.
The copied validation split retains its original Double objective. Training
scores mix goals and do not measure transfer to unseen Triples. Use separate
held-out diagnostics for that purpose.

This is a weights-only start with fresh Adam. To continue an interrupted run
from its full optimizer and RNG state, repeat the training command with
`--resume` after the first saved report. Monitor `status.json`, `history.json`
and `selected.json` in the run directory.

## Opening and spatial-head experiment

The offline solver tiles the bottom of an empty field around a T-spin Double
target. It enumerates five preparation locks with distinct non-T pieces and
inserts the T at different points in a valid first bag. The T may need to be
held until the sixth lock. Each accepted example replays legal movements and
passes the existing intermediate and final safety filters. Non-T order and
its mirror stay in one split, including every timing of the T. These are
synthetic solvable queues, not a sample of arbitrary bag orders.

The version 2 generator varies the support and overhang and tries mirrored
paths. Only engine-verified paths enter the bank. Double augmentation uses
1–10 rows plus original boards. Triples use 0–10 rows. The shape diagnostic
tests 11 and 12 rows and an extra T overhang unseen in Triple training.
The paired sweep contributes protected board identities, never training labels.

Run from the repository root with unused outputs. Wait for the bank's
`complete.json` before training. Run the arms separately on the laptop GPU.

```powershell
python -u -B -m curriculum.external.advanced --output datasets/opens-20261217 --protect-transfer logs/advanced-validation-20261217/transfer.json --protect-shapes logs/advanced-validation-20261217/full-20500/shape_sweep.json --seed 911717 --original 128 --raised 1320 --donations 120 --triples 792 --openers 384
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/opens-20261217 --weights logs/elite-offense-01/B/seed_42/model_step15000.pth --output logs/opens-20261217/spatial --train-n 2744 --eval-n 100 --updates 2500 --report-every 500 --rate 1e-6 --batch 8 --root-probability 0.5 --selection-priority success --device cuda --threads 1 --cache 8 --guided-controls datasets/natural-v6 --anchor-count 1024 --anchor-weight 5 --spatial-weight 0.03 --head-lr 3e-4
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/opens-20261217 --weights logs/elite-offense-01/B/seed_42/model_step15000.pth --output logs/opens-20261217/standard --train-n 2744 --eval-n 100 --updates 25000 --report-every 500 --rate 1e-6 --batch 8 --root-probability 0.5 --selection-priority success --device cuda --threads 1 --cache 8 --guided-controls datasets/natural-v6 --anchor-count 1024 --anchor-weight 5
```

Both arms use the same B42 weights, frozen gameplay scores, seed and
demonstration sequence. Each update draws two opening decisions, including
one from the empty board. Training uses two finishes and six preparation
positions overall. The pilot adds a shared 3×3 convolution, SiLU and 1×1
convolution to the final context feature map. At certified preparation moves
from single-path examples it predicts the demonstrated future T pivot on
the visible 20×10 grid. Its cross-entropy coefficient is 0.03. Only the new
head uses the higher rate of 3e-4. Resume states include this head and both
optimizer groups. Exported policies use the ordinary combined CNN loader.
The auxiliary head is absent during play.

Compare the two 2,500-update snapshots on identical cases. The opening
diagnostic scores any autonomous full TSD within six locks. The shape test
credits any legal Triple setup and tests final execution separately.

```powershell
python -u -B -m evaluation.diagnostics.opening_transfer --bank datasets/opens-20261217 --count 80 --models logs/opens-20261217/standard/model_update2500.pth logs/opens-20261217/spatial/model_update2500.pth --output logs/opens-20261217/openings.json
python -u -B -m evaluation.diagnostics.triple_shapes --training-bank datasets/opens-20261217 --paired-sweep logs/advanced-validation-20261217/full-20500/shape_sweep.json --heights 1 2 3 4 5 6 7 8 9 10 11 12 --shapes LSIT --model logs/opens-20261217/spatial/model_update2500.pth --output logs/opens-20261217/spatial-shapes.json
```

## Full guided construction run

The full run starts from the original B42 15k policy with fresh Adam. It
combines 256 original demonstrations, 2,048 raised Doubles, 128 donation
variants and 512 right-facing Triple variants. The Triple and donation
diagnostic measures transfer to fresh variants of familiar families. The
full bank excludes their boards and mirrors, as well as the independent
height test boards. Keep the training and evaluation sources in place.

```powershell
python -B -m evaluation.diagnostics.advanced_transfer --pilot datasets/advanced-20261217 --source datasets/backward-certified-20261213 --models logs/elite-offense-01/B/seed_42/model_step15000.pth logs/advanced-20261217/B42/model_update2500.pth --output logs/advanced-validation-20261217/transfer.json
python -u -B -m curriculum.external.advanced --output datasets/advanced-full-20261217 --protect-transfer logs/advanced-validation-20261217/transfer.json --seed 417172 --original 256 --raised 2048 --donations 128 --triples 512
python -u -B -m curriculum.run_curriculum_v6 train --bank datasets/advanced-full-20261217 --weights logs/elite-offense-01/B/seed_42/model_step15000.pth --output logs/advanced-full-20261217/B42 --train-n 2944 --eval-n 100 --updates 25000 --report-every 500 --rate 1e-6 --batch 8 --root-probability 0.5 --selection-priority success --device cuda --threads 1 --cache 8 --guided-controls datasets/natural-v6 --anchor-count 1024 --anchor-weight 5
```

Use new destinations for a new experiment. After interruption repeat the
builder with identical arguments or pass `--resume` to the trainer after a
checkpoint. The trainer reconstructs fixed targets from the original weights
and rejects a changed source, dataset or anchor configuration.

With `--guided-controls`, each update samples four raised Doubles, one
original, one donation and two Triples. Two of the eight decisions are
finishes, including at least one Triple. The other six are preparation moves.
Four ordinary positions per update come from 1,024 training-only controls
rescored by the frozen starting model. The learning objective adds five
times the centered Smooth L1 loss on ordinary positions to the mean ranking
loss over demonstrations. The weight is an experimental choice. This mode
does not use online exploration or alter the reward. The separate
`--retention` option remains zero.

Reports use a fixed sample of 100 natural validation puzzles and 100 controls.
Selection is by natural success, then safety, then certified first action.
These reports cannot establish multiplayer strength. Recheck the shortlist
on the full validation split and matched frozen games before promotion.

## Guided construction design

The reference is the balanced V3 T-spin Double trainer in
`curriculum/legacy/run_curriculum_v3.py`. The full run implements the offline
approach. The live training arm and competitive checks below are proposals.

1. Start both comparison arms from the same verified B42 15k weights. Freeze
   a copy of B42 to preserve ordinary play. Keep the S1 certification reference
   separate. The simulated legal solution supplies the tactical actions.
2. Teach each goal from the finish backwards. Sample about 25% final locks and
   75% preparation positions, following V3's one-to-three split. Include the
   penultimate lock, earlier setup choices and hold decisions. Track unassisted
   completion by family and number of locks remaining. Use V3's 80% execution
   threshold as a progress indicator, with construction practice from the start.
3. Keep certified demonstrations available throughout training. In the offline
   arm, rank a certified action above competing moves at each sampled prefix.
   An unlisted action has unknown quality. For a separately authorized live
   training arm, replay the plan from the current state before guiding a move.
   V3 used 50% assistance when a verified action existed. If garbage or a queue
   change invalidates the plan, discard it and permit safe abandonment. Log
   assisted and autonomous outcomes separately.
4. Compare the offline pilot with an otherwise matched arm that also trains
   on frozen B42 scores from ordinary positions. Use a separate training-only
   buffer and V3's centered Q-value matching. Never use validation controls
   as training examples. V3's 0.1 demonstration and 0.5 anchor weights applied
   to auxiliary DQN updates every 16 steps. Calibrate the relative losses
   before using those coefficients in a supervised-only trainer.
5. Every 500 updates, evaluate without guidance. Track safe completion and
   certified first actions by goal and height, including held-out source
   families, and compare with unchanged natural TSD validation. Test the
   shortlist against the starting checkpoint using matched frozen opponents,
   profiles, seeds and seats. Report Elo uncertainty, generated and sent APP,
   peak holes and controls. Flag a loss over V3's 40 Elo tolerance and confirm
   on additional seeds before choosing a checkpoint.

The primary architecture is the classic CNN. V3 10k is the tactical starting
checkpoint; standalone ContextSpatial remains available for comparisons. This
layout migration does not change losses, architectures, search, defaults or data
formats, and does not promote any model.

## V6 workflows

Collection uses multiple policies and engine-certified natural T-spin Double
preparation sequences. It writes resumable game-level shards, in validation,
reserved-test, then training order. Defaults target 5,000 training, 500 validation
and 500 test constructions, plus 2,000 controls across the three splits.

```powershell
python -m curriculum.run_curriculum_v6 collect --bank datasets/natural-v6
python -m curriculum.run_curriculum_v6 audit --bank datasets/natural-v6 --output <new-audit.json>
python -m curriculum.run_curriculum_v6 train --bank datasets/natural-v6 --weights best_models/curriculum_v3_10000/model.pth --output <new-training-directory> --train-n 1000 --eval-n 500
python -m curriculum.run_curriculum_v6 evaluate --bank datasets/natural-v6 --weights <model.pth> --split validation --output <new-evaluation.json>
```

These are workflow examples, not automatically launched jobs. Use `--help` on
each subcommand before running it. Collection resumes completed shards when its
pinned configuration matches; retain the original sources/settings when resuming
an existing bank. Training resumes with the same command and `--resume`, restoring
optimizer and RNG state. `--train-n` selects nested subsets, `--root-probability`
controls root-balanced sampling, and `--retention` optionally preserves ordinary
policy behavior. The architecture comes from `--weights`, including for
ContextSpatial comparisons. Use `--split test` only for reserved final evaluation.

The historical collection snapshot was validation 500 puzzles/250 controls,
test 78 puzzles/250 controls, training 0 puzzles. Those are **not current counts**;
the migration did not inspect dataset contents or infer live collector status.
The observed acceptance rate was approximately 3.82%, making collection slow.

For the December 12 unattended collection, see [the collection supervisor and
live status location](external_curriculum.md#unattended-collection). Its verified
starting state was validation 500/250, test 421/250 and training 0/0. That mixed
run was stopped on December 13 with 227 natural training puzzles and 1,500 controls
preserved. The current supervisor is external-only: do not resume natural collection
or training. External examples remain in separate banks. These are historical
counts, not a live progress report.

## External sources and diagnostics

See [external curriculum instructions](external_curriculum.md) for practice-site
generation, curated/Fumen extraction, certification and normalized replay mining.
The decoder is `curriculum/external/decode_fumen.cjs`. External banks preserve
natural validation/test shards; never run natural `collect` against an external
bank. Only load trusted local banks/checkpoints, since they contain Python objects.

```powershell
python -m curriculum.external.run_external_curriculum status --bank datasets/natural-v6
python -m curriculum.external.run_external_curriculum certify --help
python -m curriculum.acquisition.run_natural_probe --help
python -m curriculum.acquisition.run_mirror_probe --help
python -m curriculum.diagnostics.run_spatial_probe --help
python -m curriculum.distillation.run_distill_continue --help
```

## Checkpoints and conclusions

| Checkpoint | Role / historical result |
| --- | --- |
| `best_models/s1_round_20000/model.pth` | Established competitive reference, approximately 1351 historical ladder Elo |
| `best_models/s1_round_5000/model.pth`, `best_models/s1_round_10000/model.pth` | Preserved competitive alternatives |
| `best_models/curriculum_v3_10000/model.pth` | More deliberate ordinary Tetris construction; starting point for tactical work |
| `best_models/context_bootstrap_8000/model.pth` | Distilled ContextSpatial: 68.5% validation teacher agreement, centered Q MSE approximately 0.00460 |
| `logs/natural-probe-isolated/model_update1800.pth` | Classic isolated natural acquisition experiment |
| `logs/natural-probe-context-spatial/model_update1500.pth` | Matched ContextSpatial natural acquisition experiment |

V4 reached 100% prepared and synthetic T-spin success, but failed to transfer
reliably to ordinary play and weakened defense. V5's small natural bank contains
50 training and 25 held-out roots (306/132 decision nodes). Mixed training reached
10% construction success after 500 updates. Isolated classic acquisition reached
100% training success but peaked at 12% held-out, with ordinary-policy drift.

Classic spatial diagnostics retained 77% success on modified training boards but
only 6.7% on unseen mirrors; shift testing had no certified examples. Mirror
augmentation reached about 96% on mirrored training examples without meaningful
held-out improvement. ContextSpatial matched the 12% held-out peak and 77%
modified-board result, with greater Q distortion. It has not demonstrated an
advantage at this dataset size. Distillation also showed diminishing validation
returns: 57.5% agreement at 2k, 68.5% at 8k, 66% at 10k despite 88% training
agreement. These historical measurements are not new migration evaluations.

The immediate direction is more independent natural data, external puzzles and
human replay sources, larger-scale generalization comparisons, and policy
retention. Auxiliary geometric supervision and explicit planning are follow-up
options if scaling is insufficient. Advanced setups (donations, DT Cannon,
C-spin, Fractal, STSD and T-spin Triples) remain research goals, not demonstrated
capabilities. First-action preparation recognition remains the main bottleneck.

External imports have basic offline tests only. Full browser generation,
real engine import integration and CUDA training are not established by this
migration. Raw TETR.IO replay decoding remains unimplemented. Prepared-puzzle
success does not establish competitive strength or generalization.
