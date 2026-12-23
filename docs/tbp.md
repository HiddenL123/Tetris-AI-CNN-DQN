# External-engine TBP benchmark (MVP)

Reference: https://github.com/tetris-bot-protocol/tbp-spec/blob/main/text/0000-mvp.md

Offline research only. No browser, keyboard, public matchmaking or training.
The native ABI is unchanged. All model weights are frozen. The server
accepts guideline-like standard TBP JSON lines (info/rules/ready/start/
suggest/suggestion/play/new_piece/stop/quit). It requires at least five
public previews after the active piece; uses the lower 22 rows of a
40-row bottom-first board, rejecting occupied upper rows; handles O and I
rotation centers and legal SRS movement witnesses. Same-piece hold cannot
be encoded by MVP and is excluded from our choices. For midgame start,
the server infers a compatible seven-bag phase from public pieces; it
never obtains a private tail. Unsupported occupied rows or invalid states
produce an error instead of truncation. Server rules profile is a CLI
choice, not a negotiated rules extension.

## Windows first run

From the repository root on az-v21-ranked-pbt:

```powershell
git pull --ff-only
python -B -m unittest discover -s tests -p "test_tbp.py" -v
$champion = "best_models\opens_recovery_20000\model.pth"
$bot = "C:\path\to\your\tbp-engine.exe"
python -u -B -m evaluation.run_tbp_benchmark --model $champion --policy dqn-greedy --bot-exe $bot --episodes 1 --cap 30 --think-ms 100 --output logs/tbp-smoke
```

The external path is a placeholder: install/build a TBP-compatible engine,
and verify its executable supports standard TBP on stdin/stdout. Use
--bot-cwd for an engine's working directory, or --bot-command with a
JSON array of arguments for engines requiring arguments. No shell launch.

For a full matched experiment (default balanced profile, six seeds,
two seat orders, cap 300):

```powershell
python -u -B -m evaluation.run_tbp_benchmark --model $champion --policy dqn-greedy --bot-exe $bot --episodes 6 --cap 300 --think-ms 100 --ladder logs/tbp-ladder.sqlite3 --output logs/tbp-dqn-greedy
python -u -B -m evaluation.run_tbp_benchmark --model $champion --policy dqn-mcts --bot-exe $bot --episodes 6 --cap 300 --think-ms 100 --ladder logs/tbp-ladder.sqlite3 --output logs/tbp-dqn-mcts
```

DQN MCTS defaults: depth 7, 4 roots, 2 scenarios, 4 rounds per
root/scenario (not equivalent to 64 AZ simulations). Optional
--dqn-time-ms is a soft search limit. AZ policies: az-greedy, az-mcts
(64 simulations default), az-hybrid (requires --champion). Use the exact
local AZ checkpoint path. E.g.:

```powershell
python -u -B -m evaluation.run_tbp_benchmark --model $model --policy az-mcts --simulations 64 --bot-exe $bot --episodes 6 --cap 300 --think-ms 100 --ladder logs/tbp-ladder.sqlite3 --output logs/tbp-az64
Get-Content logs/tbp-az64/results.json -Raw | ConvertFrom-Json | Select-Object -ExpandProperty summary
python -B -m evaluation.rate_tbp_ladder --run logs/tbp-dqn-greedy
```

The last command anchors the TBP-specific rating at the local DQN
competitor in that run (1000 Elo). Use the same anchor across reports.
Only decided, connected games produce relative estimates. This is not
a calibrated global leaderboard. Shared database rejects incompatible
cap/PPS protocols; duplicate seed/seat/profile matches are reused.
Different engine settings are distinct competitor identities. Use pinned
executables and record any engine configuration files separately.

## Serve our models

```powershell
python -u -B -m evaluation.tbp_server --model $champion --policy dqn-greedy
```

Configure the above command in a TBP-compatible frontend. Stdout contains
protocol messages; diagnostics go to stderr. The process waits for input.
The same server supports the other four policy modes. It does not implement
a realtime frontend or any online-game automation.

## Metrics and constraints

Each completed game writes results.json (both sides, per-game and summary).
protocol.json pins configuration and hashes; competitors.json identifies
the rating database; external.stderr.log records diagnostics. Invalid
suggestions are counted; if all suggestions fail legal placement/spin
matching, that engine forfeits. Transport timeouts/crashes abort rather
than being counted as skill losses. A restart with a new output directory
and the same shared ladder can reuse already-recorded games.

MVP TBP does not expose pending incoming garbage or opponent summaries.
The native policy therefore masks those fields, uses boolean B2B and
neutral clock/last-action context. Simulator scoring/garbage are unchanged.
Incremental play/new_piece maintains the external engine's state when
geometry and public state agree. Garbage insertion or state mismatch
causes stop/start, counted as a resynchronization. External engine may
lose bag-phase knowledge on reset and may disagree with our 22-row spawn
or spin rules. All placed blocks are serialized as G because simulator
stores binary occupancy. These limitations can affect strength.

Equal simulated PPS is NOT equal CPU/GPU time. --think-ms is a minimum
waiting period before requesting the external suggestion, not a deadline;
external engines can ponder between requests. Latency includes request
delay, process communication, and move conversion. The native engine
may use CPU/GPU concurrently with external pondering. Do not compare this
rating with the old full-context ladder. Profiles combo/pressure are
experimental because TBP does not negotiate our exact attack tables.

Initial implementation is source-only; run native regression tests and
a short actual external-engine smoke before a full tournament. Standalone
empty-board/recovery suites, hard equal-compute isolation, engine-specific
garbage extensions, and real external interoperability measurements are
future work.
