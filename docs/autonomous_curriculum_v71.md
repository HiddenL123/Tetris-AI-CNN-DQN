# V7.1 complete-trajectory acquisition and learning-rate comparison

Start from the exact V7 zero-anchor 5,000-update weights, not model_best. Each arm starts with fresh Adam and an empty new comparison replay pool, because the training objective and pair layout have changed. The V7 run and full-state archive remain untouched. Same architecture, existing data, original V7 calibration and validation seed, no anchors. Reserve the original ordinary control split; agreement is now relative to the 5k parent, not the original champion. Initial suffix horizons are the reported V7 5k values (opening 4, original 4, donation 4, raised 3, triple 3), clipped to available calibration depths.

Default matched screen: 1000 attempted updates per arm, rates 3e-6, 1e-5, 3e-5, report every 250. The two elevated rates are an explicit exception ONLY for this acquisition experiment, not DQN or V7. No automatic promotion or Elo stopping. Finite loss/gradient checks and clip norm 5 still apply. A higher rate may damage both old and new skills; the run measures acquisition, not assumed permanent improvement.

```powershell
python -u -B -m scripts.run_curriculum_v71 --execute --rates 1e-5 --updates 8 --report-every 4 --calibration 2 --eval-n 4 --anchor-count 8 --beam 2 --width 2 --output logs/v71-smoke
python -u -B -m scripts.run_curriculum_v71 --execute
```

Search runs on actual autonomous states, keeps exact legal paths, and prefers safe high-attack continuations, using named spins only as a tie-break and a search hint. A safe high-APP alternative is not penalized for lacking a named spin. Starting at a selected actual state, replay the best observed safe full continuation. At each later prefix probe a competing legal action followed by greedy rollout. Only observed inferior outcomes yield a pair, not every prefix necessarily yields one. No path is followed by the policy during evaluation; no teacher correction during the original autonomous rollout. Prefix supervision is weighted 2 for preparation and .5 for final execution, normalized over the fresh trajectory. One optimizer step per attempt, fresh trajectory loss plus 25% replay loss (or replay alone when no fresh comparisons). The 2048-pair pool uses margin violation and attack gain for priority, family-aware sampling with 20% uniform exploration within family, and sampled low-priority eviction. Priorities are refreshed on use; they are not a new optimality certificate and may be stale. Log actual gradient steps, clipped gradients, trajectory count, preparation pairs, named positive pairs, and natural named rollouts.

Adaptive sampling uses initial base weights 45 opening / 25 natural / 20 raised / 5 original / 2.5 donation / 2.5 triple, multiplied by .25 + failure rate for tactical families and normalized. Opening suffix training 65% of draws, complete construction 35%; each family progresses independently at 80% suffix success. Adaptive sampling and model-generated trajectories diverge between rates; only the starting conditions and random streams are matched, not exact training examples. No broad natural collection. No explicit opportunity detector or exhaustive search. More search work than V7.

Output: logs/v71-trajectory-rate/comparison.json and per-rate history, training_state.pt, model_update*.pth, model_best.pth, model_final.pth. Resume with original options plus --resume; selecting an original rate subset and increasing --updates is allowed. The initial plan and other arms stay intact. Example after full screen:

```powershell
python -u -B -m scripts.run_curriculum_v71 --execute --resume --rates 1e-5 --updates 3000
```

Choose continued rate using sustained opening and natural tactical progress, not temporary competitive Elo alone. Compare independent opening queues and frozen competitive games before promotion; no automatic RL. The selected model_best uses V7's opening-plus-validation selection metric; keep final and intermediate checkpoints regardless. Existing validation is development data, not a fresh independent test.
