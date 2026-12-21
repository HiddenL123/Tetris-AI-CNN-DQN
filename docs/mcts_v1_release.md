# V1 release: search-assisted DDQN and solo GUI

No training or promotion is performed by updating source. Existing checkpoints and beam search remain intact.

## Verify and choose the source
```powershell
python -B -m unittest discover -s tests -v
python -u -B -m evaluation.evaluate_mcts --model logs/v72-mcts-acquisition/lr_1e-05/model_update1000.pth --methods greedy mcts --batch-size 256 --output logs/v1-source1000.json
python -u -B -m evaluation.evaluate_mcts --model logs/v72-mcts-acquisition/lr_1e-05/model_update2500.pth --methods greedy mcts --batch-size 256 --output logs/v1-source2500.json
python -u -B -m evaluation.evaluate_mcts --model logs/v72-mcts-acquisition/lr_1e-05/model_update3000.pth --methods greedy mcts --batch-size 256 --output logs/v1-source3000.json
```
Same pilot seeds/settings; use independent seeds and longer games to confirm. Default proposed source is update3000; choose explicitly with --weights. Compare board health, generated/sent APP and decision times, not just tactical-puzzle scores. Profile results include candidate generation, inference and simulation/copy time; remaining overhead is not attributed.

## Final training
```powershell
python -u -B -m scripts.run_mcts_v1 --execute --steps 12 --warmup 2 --memory 16 --train-batch 2 --fraction 1 --depth 2 --roots 2 --simulations 1 --eval-every 0 --save-every 6 --output logs/mcts-dqn-v1-smoke
python -u -B -m scripts.run_mcts_v1 --execute --resume --steps 16 --warmup 2 --memory 16 --train-batch 2 --fraction 1 --depth 2 --roots 2 --simulations 1 --eval-every 0 --save-every 6 --output logs/mcts-dqn-v1-smoke
python -u -B -m scripts.run_mcts_v1 --execute
```
50k placements, constant epsilon .05, fresh Adam 1e-6, fresh prioritized replay, target=online then usual synchronization every 1000 steps, one-step Double DQN update every four placements, frozen archive training panel 70% of episodes and mixed heuristics otherwise. Panel hash verification is mandatory. MCTS selected on 5% of nonrandom decisions, adjustable via --fraction; depth adaptive with periodic full seven-placement probes, three roots/one scenario/two rollouts. No wall-clock cutoff during training, preserving reproducibility. All policy/replay input masks legacy opponent summaries consistently; real battle reward and shaping unchanged. This is off-policy DQN with search-assisted behavior, NOT a search-based bootstrap target. Learning can temporarily regress. No automatic rollback. Save every 5k, greedy panel validation every 5k; model_best is a greedy-panel development selection, not final search-assisted champion. Full-state resume uses same flags plus --resume, --steps total. Source paths remain untouched. Output logs/mcts-dqn-v1; mcts_training.json and TensorBoard track calls/changes/depth and time.

## Search optimization
Batch independent root/scenario frontier Q evaluations in chunks, optionally compare serial (--batch-size 0) on the same seeds. Floating-point batch differences can change close ties. Model-call profiling included. Exact masked candidate-input cache is bounded and only for unchanged GUI weights. No cache reuse across optimizer updates. Cache is not a persistent tree: sampled future queue/garbage invalidates many branches. Full cross-move subtree reuse, root progressive widening, full native simulator and learned budget controller are deferred. Adaptive policy is a simple heuristic, soft deadline between calls, greedy fallback on no completed round. Target depth is seven, not guaranteed.

## Final confirmation (after training)
```powershell
python -u -B -m evaluation.evaluate_mcts --model logs/mcts-dqn-v1/model_best.pth --methods greedy mcts --batch-size 256 --seed 76600 --episodes 3 --max-pieces 150 --output logs/v1-best-confirm.json
python -u -B -m evaluation.evaluate_mcts --model logs/mcts-dqn-v1/model_final.pth --methods greedy mcts --batch-size 256 --seed 76600 --episodes 3 --max-pieces 150 --output logs/v1-final-confirm.json
python -u -B -m evaluation.run_frozen_elo logs/mcts-dqn-v1/model_best.pth --device cuda --threads 1 --seeds 2 --seed 76700 --output logs/v1-frozen-elo
```
Frozen Elo is unassisted with ordinary legacy observations, whereas the MCTS pilot masks opponent summaries. MCTS pilot is vs heuristic and fixed simulated placement rate (planning time not charged in-game). Not a measured live competitive MCTS Elo. Compare also the source on the same confirmation settings before selecting manually. Keep the independent seed ranges separate from development.

## GUI
```powershell
python -m external_clients.jstris_visual --gui --model logs/mcts-dqn-v1/model_best.pth --inference-device cuda --capture-backend mss-region --debug-events-only --pause-passive-preview --search-mode adaptive --allow-soft-drop
```
Load a manually chosen model while disarmed, calibrate five preview slots, arm only a fresh permitted Jstris solo game. Greedy remains available, adaptive chooses requested depth/breadth from height and thinking budget, fixed MCTS tries requested depth. Soft budget (in-flight GPU/simulator call not preemptible). No stale movement after queue changes; focus and F9/Esc checked during planning. Public tracker advances after verified locks including empty hold; post-hold preserves the selected landing if it is still reachable, otherwise uses legal greedy correction. Gravity correction remains greedy for responsiveness. Unknown incoming attacks are not predicted. Cache exact model inputs only. Search info logged and session activity shows requested depth, completed rounds, nodes and latency. If no round completes, use greedy fallback; do not claim seven-placement planning actually completed. No live Windows test performed in source edit environment. Verify with short solo runs and debug events before longer use. No public rooms, network/browser injection or unarmed playback. Visual tracking/garbage/lock behavior must be validated locally.

Archive chosen weights only after confirmation; do not overwrite best_models. V1 not a completed empirical release until training and local verification pass.
