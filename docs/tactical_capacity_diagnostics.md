# Tactical capacity diagnostics

Run from the repository root:

```powershell
python -u -B -m scripts.run_tactical_diagnostics
```

Default: 20 roots per family (100 total for the current bank), 10 separate held-out roots per family, up to 20 certified paired mirrored and lifted variants each, 40 independent validation roots, three arms of 600 full-trajectory updates at 3e-6. Same root/path stream and initialization; anchor weight 5 vs 0 vs 0 with a zero-output extra width-96 context-spatial CNN. The latter changes capacity AND inductive bias, not a pure width ablation. The default is a short screening run, not a definitive overfit test; increase --updates and use a new --output if needed. The anchor agreement audit uses 32 separate control roots never used as anchors in this diagnostic run. It is still not a competitive retention test.

All evaluations are autonomous, without teacher forcing. Training uses all certified paths in the replay tree as ranking positives, sampled one complete path at a time. There is no online DQN or new dataset collection. Mirror variants rebuild the context and lift variants add two garbage rows; only legal certified variants are evaluated. They are paired with training roots, not independent families, and are not used in training. A variant may be present elsewhere in the original bank or champion training history; transfer is relative to this diagnostic subset, not proof of novel geometry. Report actual variant counts; none may be available for a family.

Search compares identical cases under greedy inference versus a receding horizon of three placements, beam width two, using leaf Q to rank branches (not summing Q values). Narrow beam failure does not rule out planning. All model states and reports are confined to the new output folder. Existing output folders are not overwritten. Expanded models are diagnostic-only state dictionaries, not standard deployable checkpoints. The script does not promote models. Reports are updated after each arm; per-arm history is written every report interval. No competitive claims follow from these puzzle benchmarks alone.

For a smaller smoke test use --per-family 2 --held-per-family 1 --variants 2 --natural-count 2 --anchor-count 8 --updates 2 --report-every 1 --search-count 2 --output logs/tactical-diagnostics-smoke.
