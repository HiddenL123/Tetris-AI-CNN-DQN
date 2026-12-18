# Matched APP curriculum comparison

Restart from Opens Recovery 20k. The preceding flexible promotion experiment
collapsed: validation APP 0.443 to 0.175 and champion control agreement 47%.
Keep its outputs and the earlier trajectory run unchanged. No auto-promotion.

A = complete teacher trajectory, stable best-positive ranking. B = A plus
APP-equivalent legal alternatives. C = B plus progressive suffix training.
All arms share the same starting weights, Adam 1e-6, seed, fixed calibration
split, natural validation, uniform family sampling, four champion anchors
per update, and loss weights (first decision 2, subsequent decisions 1).
This is a matched revised control, not an exact reproduction of the old run.
Anchor loss includes centered Smooth L1 and a small champion preference
penalty capped by the champion's actual margin. No frozen promotion targets.

B/C probe at most two disagreements with a legal greedy continuation, compare
generated attack over the same original horizon (tolerance 0.05 APP), require
endpoint safety, and accept equally good or better routes. Failed probes are
not proof of impossibility; the original ranking still treats unverified
moves as comparison alternatives. Cache up to four accepted complete paths
per training root in the resumable checkpoint; reuse them at shared prefixes.
No bank mutation. C starts at the last placement and advances one preparation
step when mean fixed calibration suffix success is at least 80% and each
family at least 60%. A quarter of its updates revisit shorter suffixes.
Full autonomous APP evaluation is unchanged across all arms. C trains fewer
positions per optimizer update early on; report position counts alongside
update counts. Calibration roots are held out of this run but not necessarily
unseen by the parent. No independent competitive strength claim.

Run from the repository root:

```powershell
python -m unittest discover -s tests -p "test_comparison_curriculum.py"
python -m curriculum.run_app_comparison
python -u -m curriculum.run_app_comparison --execute
```

The default command without execute only prints the plan. Run one arm with
--arms A (use a distinct output for separately planned runs). Default 500
updates per arm, report every 100, GPU sequentially. To continue interruption
repeat identical command with --resume. If interruption occurs before first
checkpoint inspect the incomplete output rather than overwrite it.
Results: logs/opens20k-app-comparison/{A,B,C}/history.json and comparison.json.
The launcher does not automatically extend beyond 500 updates or promote
weights. Compare calibration success, full autonomous generated and sent APP,
named spin completion, champion agreement, alternative acceptance, and
tactical positions. Test shortlisted policies against the frozen opponent
panel before considering promotion. Existing curriculum modes unchanged.
