# Experimental C++ bit-parallel move generation

The original native FIFO BFS remains default. The new backend uses one uint64
column mask for each horizontal origin, rotation and last-move class. Collision
masks are intersections of shifted empty board columns. Flood fill closes
zero-cost downward transitions before exploring horizontal/rotation cost layers.
SRS kicks are applied in order, removing each successful source before trying
the next kick, even if its destination was already visited. Parent witnesses
produce legal paths for every landing. The original mandatory initial hard drop
is retained. Normal and held-piece searches use the same backend.

The search minimizes the legacy counted cost (horizontal movement and rotation
cost one; down costs zero), rather than using FIFO first discovery. It should
contain all reference actions, and can find additional legal actions under the
depth cap. Candidate order and witness paths differ, so identical MCTS decisions
are not expected. Last-move classes are preserved, including spin-eligible
rotations and otherwise equivalent action encodings. No pruning or canonical
deduplication of distinct CNN inputs is introduced. The current CNN, MCTS,
reward/garbage rules and RNG are unchanged. Both own-board and opponent searches
use the selected generator; compare engine strength carefully. Hard-drop-only
search and unsupported dimensions keep the existing implementation.

ABI 3: rebuild the content-hashed native library in an isolated worktree if
the ongoing validation has not finished. No existing output should be overwritten.

## CPU checks

```powershell
python -m scripts.build_native_search
python -B -m unittest discover -s tests -p "test_bitparallel_movegen.py" -v
python -B -m unittest discover -s tests -p "test_native_search.py" -v
python -B -m unittest discover -s tests -p "test_native_exact.py" -v
python -B -m unittest discover -s tests -p "test_mcts_search.py" -v
python -u -B -m evaluation.benchmark_movegen --positions 100 --repeats 5
```

The tests compare the entire landing set to an independent scalar Dijkstra
oracle, require all old landings, and replay witnesses with the original
Python movements. Tests cover low/deep stacks, walls, depth limits, all seven
pieces, hold and v4/v5 observations. The microbenchmark measures the entire
native enumeration wrapper, including witness construction and Python decoding.
No missing actions are allowed; any missing action stops the benchmark.

## Matched MCTS pilot after active validation finishes

Compare both arms using identical champion weights, seeds, rules, limits,
batch size and exact-native setting. Enable exact-native only after its
separate parity suite passes.

```powershell
python -u -B -m evaluation.evaluate_mcts --model best_models/opens_recovery_20000/model.pth --methods mcts --movegen bfs --batch-size 256 --episodes 2 --max-pieces 50 --seed 76830 --output logs/movegen-bfs-mcts.json
python -u -B -m evaluation.evaluate_mcts --model best_models/opens_recovery_20000/model.pth --methods mcts --movegen bitparallel --batch-size 256 --episodes 2 --max-pieces 50 --seed 76830 --output logs/movegen-bitparallel-mcts.json
```

The environment flag works with other native-enabled runners:
`$env:TETRIS_MOVEGEN = "bitparallel"`. Remove it to restore BFS.
For pure exact native-kernel parity use BFS explicitly (remove the flag).
Do not treat a fast microbenchmark as proof of full MCTS speedup or strength.
A future native simulation state can avoid generating witnesses for hypothetical
landings; this implementation deliberately retains them so existing realistic
simulation and the visual-client movement contract are unchanged.
