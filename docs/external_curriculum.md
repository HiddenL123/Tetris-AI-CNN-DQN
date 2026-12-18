# External curriculum bridge (V6)

Run these commands from the repository root. The implementation lives in `curriculum/external/` and imports the preserved V5/V6 modules. This is an opt-in experiment, not a replacement for V6. Pause the original collector while forking a bank. The source bank is read-only; the new bank is a snapshot and will not automatically acquire new evaluation shards. Never run V6 `collect` against the external bank. Only load trusted local model/shard files (V6 uses pickle for engine snapshots).

## Practice-generator smoke test

The upstream README inspected on December 12, 2026 declares Apache License 2.0.
The local generator runs in Chromium with external network requests blocked.
No online leaderboard or remote game service is used. Keep the upstream source
and its attribution. The Fumen repository's package.json declares MIT; provenance
for this collection run is recorded in `logs/collection-20261212/sources.json`.

```powershell
 git clone --depth 1 https://github.com/himitsuconfidential/downstack-practice.git external/downstack-practice
 python -m pip install playwright
 python -m playwright install chromium
 python -m curriculum.external.run_external_curriculum generate --site external/downstack-practice --output datasets/external-practice-smoke.jsonl --count 100 --attempts 500 --pieces 5
 python -m curriculum.external.run_external_curriculum certify --base datasets/natural-v6 --bank datasets/natural-v6-external-smoke --input datasets/external-practice-smoke.jsonl --count 25 --external-only
 python -m curriculum.external.run_external_curriculum status --bank datasets/natural-v6-external-smoke
```

The generated starting position is interpreted before the site's optional initial hold: the original shuffled stream is the active piece followed by previews. The source generator uses backward construction, not human gameplay. Candidate generation alone is not certification. Certification runs the same V5 bounded live search, rejects immediate and teacher-already-solved attacks, checks board safety and creates the usual V6 node records. Accepted yield is unknown until tested. Synthetic preview tails and battle context are tagged in each row. The cap is restricted to known pieces (with one extra piece allowed for empty hold).

Use a separate full input file/bank after smoke testing. `generate --count` is the target number of distinct raw candidates (existing JSONL records count toward it). `certify --count` is the target number of external accepted roots, not total roots. Re-running `certify` with identical input/settings preserves accepted shards and may re-evaluate rejected inputs. Input SHA-256 is pinned to prevent changing an in-progress import. A shortfall is printed if the file is exhausted. An external-only bank omits existing training shards, including controls, but copies evaluation shards unchanged. Use zero retention when training such a bank. Without `--external-only`, existing V6 training shards and controls are copied as well.

## Fumen library

With permission to use the diagrams, clone https://github.com/eight04/fancy-t-spin locally, then:

```powershell
 git clone --depth 1 https://github.com/eight04/fancy-t-spin.git external/fancy-t-spin
 npm.cmd install --no-save tetris-fumen
 python -m curriculum.external.run_external_curriculum extract --input external/fancy-t-spin --output datasets/fumens.jsonl
 node curriculum/external/decode_fumen.cjs datasets/fumens.jsonl datasets/fumen-puzzles.jsonl --static
 python -m curriculum.external.run_external_curriculum certify --base datasets/natural-v6 --bank datasets/natural-v6-fumen --input datasets/fumen-puzzles.jsonl --count 250 --external-only
```

The extractor scans literal Fumen strings from the Markdown collection excluding its PC-table subdirectory. Decoder uses the documented `tetris-fumen` API. It retains lock footprints and pre-lock geometry. For Fumens without an actual queue it constructs a synthetic queue; static fields use a deterministic synthetic permutation only with `--static`. Unsupported field transformations, non-locking operations and occupied hidden rows are rejected. Fumen sources are not human replay observations. Original source data and licenses remain the responsibility of the user.

The optional `curated` command reads the practice site's `learnfromai.json` (small hand-authored set, not a large corpus):

```powershell
 python -m curriculum.external.run_external_curriculum curated --input external/downstack-practice/learnfromai.json --output datasets/curated-ai.jsonl
```

## Human replay bridge (normalized input only)

Raw TETR.IO `.ttr` and `.ttrm` replay decoding is **not implemented**. Do not pass those directly to `mine`. A version-specific decoder must first reconstruct every lock, the field immediately before it, current/preview stream, hold and lock footprint. The official public TETRA CHANNEL API does not document the main-game replay API; this tool does not use undocumented endpoints or credentials. Obtain authorized replay data separately.

One JSON object per game per line, with `game_id` and `locks`. Each lock has `board` (top-down 20x10 or bottom-aligned shorter rows), `stream` (current first, then known next pieces), `hold` (piece letter or null), `placed`, `cells` (four `[x,y]` pairs in the 20-row top-down visible field), `lines`, `spin` (engine-style `T Full` for full T-spins). `mine` extracts 2–4-lock windows ending in a reported TSD. The engine verifies every footprint against legal candidates, matches preceding board geometry and requires a genuine full TSD. A mismatch is rejected, not silently repaired. Original garbage timing is not reconstructed; certification occurs in a synthetic balanced battle context. The result is a legal counterfactual demonstration, not a full-fidelity replay of the human match.

```powershell
 python -m curriculum.external.run_external_curriculum mine --input datasets/normalized-replays.jsonl --output datasets/replay-puzzles.jsonl --depth 4
 python -m curriculum.external.run_external_curriculum certify --base datasets/natural-v6 --bank datasets/natural-v6-replays --input datasets/replay-puzzles.jsonl --count 1000 --external-only
```

## Training

Check counts using `status`. Choose `--train-n` no larger than available training roots and `--eval-n` no larger than existing validation roots. Example for a bank with 250 or more training roots and 500 validation roots:

```powershell
 python -m curriculum.run_curriculum_v6 train --bank datasets/natural-v6-fumen --weights best_models/curriculum_v3_10000/model.pth --output logs/v6-fumen-250 --train-n 250 --eval-n 500 --epochs 40 --report-every 250
```

Exact original V6 validation/test boards are excluded by both V6 geometry keys and board-only comparison. External examples are all training-only; source-family metadata is retained, but independence and near-duplicate removal are not guaranteed. The original V6 ranking objective still treats uncertified actions as comparison alternatives; this experiment does not solve that limitation. Final test may still be incomplete in the source snapshot. Do not select checkpoints using test results.

## Unattended collection

**December 13 priority change:** the old mixed supervisor was stopped at a shard
boundary, preserving 227 natural training roots and 1,500 controls. Natural
collection and training must not resume. `curriculum.run_collection` is now
external-only; the former natural phases and `--natural-train` option were removed.

The direct-demonstration bank is `datasets/backward-certified-20261213`. Its bulk
supervisor uses `logs/external-only-20261213/bulk/status.json`, a 5,000-certified-root
target, immutable raw batches and a 100,000-candidate ceiling. The first useful
milestone is 1,000 certified roots. Check status for actual progress; target counts
are not a claim of completion. Previous external banks and smoke artifacts remain
intact. No model training is launched.

`generate --demonstrations` captures the upstream backwards generator's intermediate
boards before `play()` discards them. It records placement footprints and the last
three preparation moves plus the final TSD, using a clearly labeled synthetic
solution-order queue. Certification matches legal engine actions to the recorded
footprints and resulting boards, then verifies the terminal TSD, teacher failure
and safety criteria. It does not rediscover these demonstrations with beam search.
Successful paths are positive labels; unverified alternative actions are not
proven failures. This path currently certifies TSDs, not TSTs or entire advanced
named setups. Existing Fumen imports remain separately labeled by source and queue
origin. Earlier smoke attempts are retained rather than overwritten.

### Previous mixed run (stopped; historical context only)

`python -m curriculum.run_collection --help` describes the resumable supervisor.
The December 12 run uses `datasets/natural-v6-external-collection` for external
training examples and `logs/collection-20261212/supervisor/status.json` for status.
It generates immutable 250-candidate batches, certifies each before generating
the next, and cycles 5/6/7-piece generators. It uses one worker and two CPU
threads, retries failed commands up to three times, and stops safely at an 8 GiB
worker RSS limit or 5 GiB remaining disk space. Stage logs and elapsed times are
retained. Stop the supervisor and its own child together if stopping manually.

After 1,000 raw practice candidates, it collects the first 250 natural training
roots before continuing external batches. Its final natural phase targets 5,000
training/1,500 control examples and completes the 500 reserved tests. Changing
`--split-order validation train test` changes scheduling only; each split retains
its seed stream. `--exclude-bank` excludes external training board geometry from
new natural data, including future final-test examples. The external bank retains
its frozen 421-test snapshot; use the completed natural bank for full final tests.

For manual incremental certification, `certify --batches` accepts distinct input
files in a **new** bank while pinning their hashes and common certification settings.
Never modify an already imported file. Legacy single-input banks keep strict
single-file pinning. Progress cursors checkpoint every ten records; accepted
shards are committed individually. Single-writer file locks prevent concurrent
collectors using these entry points. Orphan shards from interruptions are retained
and skipped rather than overwritten. Evaluation puzzles **and controls** are
excluded by visible board geometry. Certification quality checks are unchanged.

The original 100-candidate practice smoke produced 8 certified roots, short of the
requested 25. All eight loaded through V6 and their legal construction paths
replayed successfully. The Fumen decoder found 21 demonstrated placement windows
and certification accepted 7; none had an authentic supplied queue. They retain
the diagram, source URL and explicit synthetic-queue labels. Browser generation
and CUDA inference/certification now run locally; no model training is part of
this job. Bulk targets are still in progress. A bounded replay-source search did
not establish a licensed ready-to-use lock-state dataset, so raw replay decoding
remains deferred.

### Original authoring checks

Python compile, CLI parsing, six offline unit tests and JavaScript syntax passed. Full browser generation, installed Fumen decoder, real engine certification, and GPU training were not executed in the authoring environment; GitHub access from the container failed DNS resolution and the external engine is not installed there. Start with the smoke test. No speedup or imported yield is asserted.
