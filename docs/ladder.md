# Internal competitive ladder

Use `python run_ladder.py --help`. Register immutable weight files with
`python run_ladder.py register --model best_models/example/model.pth --name example`.
Then run `python run_ladder.py evaluate --model example --against heuristic_balanced_v1 --seed 119000 --seeds 5`.
Use `python run_ladder.py leaderboard` or `leaderboard --json`.

Each opponent gets six games per seed (three fixed profiles, swapped seats).
Both policies play at 1 PPS; cap 1000; no exploration, teaching or training.
The historical v1 heuristic coefficients are frozen inside the ladder adapter.
This differs from historical panels with aggressive/defensive speed handicaps.
Do not mix their results into this protocol. Reserve distinct evaluation seeds.
The SQLite database in ratings/ladder.sqlite3 is the permanent match ledger:
back it up. Interrupted evaluation can resume with the same arguments; completed
match keys are skipped. Registering identical file bytes at a new path updates
the existing identity. Retire competitors with `retire NAME`; this never deletes
weights or historical matches. Even the anchor may retire.

Ratings use regularized Bradley–Terry on decided games, with balanced heuristic
fixed at 1000. Draws and caps are reported separately, not rated as losses or
draws. A 600 Elo Gaussian prior centered at 1000 prevents infinite estimates.
Unconnected competitors remain unrated. Standard errors derive from the
penalized Hessian and do not account for shared seed clusters or model mismatch;
ratings are internal, not human TETR.IO ratings. Keep protocol v1 stable;
if simulator semantics change, use a new database/protocol rather than silently
mixing incomparable results. No historical imports or automatic PBT selection
are implemented yet. External engine adapters are future work.
