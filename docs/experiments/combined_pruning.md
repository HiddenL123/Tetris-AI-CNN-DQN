# Combined champion pruning pilot

Source: `best_models/pilot_primary_10k_residual/model.pth`, the trained classic-onehot base plus trained Context-Spatial correction. This is not a new ensemble of unrelated models. Both branches' weights are copied, and their outputs remain summed. The original archive is immutable.

`combined_pruned_v1` records physical layer widths in `model_config`. The unpruned clone is output-identical before recovery. All variants allow both branches to train during recovery, including the control. This differs from the original frozen-base residual training. Adam/replay start fresh and target equals online; historical optimizer states are not transplanted across shapes.

Pruning removes selected projection/head neurons and correction spatial projection channels, including their downstream input columns. Normalized convolution trunks, normalization widths, context encoding and attention stay intact. Importance is mean absolute post-activation times downstream L1 weight on calibration candidate placements. This heuristic does not guarantee preserved playing strength.

Preparation uses CPU, all three rule profiles and ordinary/recovery trajectories. Calibration seeds116000–116002 and held-out diagnostic seeds116100–116102 each produce36 positions. These diagnostics are small, source-driven samples, not match evaluations. They are now inspected seeds.

| Variant | Parameters | Total reduction | Held-out action agreement |
| --- | ---: | ---: | ---: |
| Unpruned control | 4,850,323 | 0% | 36/36 |
| Prune10 | 4,468,448 | 7.9% | 35/36 |
| Prune25 | 3,743,207 | 22.8% | 36/36 |
| Prune40 | 3,192,721 | 34.2% | 35/36 |

Names describe requested reductions in selected widths; actual widths round up. Parameter reduction is not a runtime speedup claim. Masked-reference tests cover v4/v5, exact cloning, trainability, source immutability, artifact loading, full-state resumption and cross-config rejection.

Prepare a new directory:

```powershell
python -m rl.experiments.prepare_pruning_pilot --output logs/combined-pruning-prepared-20261208
```

Run sequential gameplay and recovery comparison:

```powershell
python -m rl.experiments.run_pruning_pilot --prepared logs/combined-pruning-prepared-20261208 --output logs/combined-pruning-pilot-20261208 --recover
```

Omit `--recover` for raw evaluation only. Each of four raw variants faces the same33-game selection panel, seed116200, cap300, three profiles, three heuristics and four historical CNNs with swapped CNN seats. The output-identical raw control stands in for the original source.

Recovery then trains all four variants sequentially for5000 placements each: fresh Adam3e-6, empty replay, target=online, epsilon.05, warmup2000, matched seed116400 and historical ranked-pilot reward/recovery/teacher/opponent controls. Each recovered endpoint receives the same selection panel. Both branches train, so compare against the recovered unpruned control as well as raw control. No PBT copying or automatic promotion occurs. Confirmation116300–116302 is reserved, not automatically run. Wins/losses/caps remain separate; decided win rate excludes caps.

Progress: `<output>/status.json`; results: `<output>/summary.json`; chart directory: `<output>/charts`; detailed games: `<output>/evaluations`. Full states remain under `<output>/training/<variant>/checkpoint_latest.pt`. Runs refuse existing output directories and require4GiB free for recovery; a later low-space check preserves completed artifacts and stops before the next stage.
