# Guide50 cloud migration

Implementation branch: `cloud-runpod-az-v21`, based on `az-v21-ranked-pbt`.
No provision, upload, image push, training continuation or promotion is performed by
these preparation commands. Existing experiment/checkpoint bytes stay in place.

## Resume contract

`logs/az-v21-pbt-guide50/population.json` commits round 2. Round 3 is next;
`round_003_attempt01` is incomplete and preserved. The original runner creates
`round_003_attempt02` when continuing the transported experiment. A failed round
restarts in another attempt directory, **not at an unfinished game or slot**.

Six learners retain their weights, Adam moments, lineage counters, immutable replay
references, ranked archives and recipient learning rates (3e-7, 1e-6, 3e-6).
Initial migration keeps 64 simulations, batch leaves 8, Guide50 root mixture .50,
temperature .15, original seeds, frozen opponent roster, replay fractions and
confirmation protocol. The DQN champion is
`best_models/opens_recovery_20000/model.pth`.

Windows separators in population path fields are normalized **in memory**, on both
sides of the strict resume-identity comparison. Anchor manifest paths are interpreted
portably without changing the manifest. Weights, optimizer tensors and NPZ shards
are copied byte for byte; no pickle conversion, new optimizer or replay reset occurs.
Repository-relative paths are required by packaging. Absolute external dependencies
fail clearly rather than being silently remapped. Use only trusted checkpoints.
GPU/kernel/platform changes need not be bitwise deterministic across Windows/Linux.

The 2500 internal Elo and .80 generated APP goals remain long-term evaluation goals,
not rewards, termination conditions or evidence of strength. No learning objective
or official rating/promotion rule is changed.

## Local preparation

Run from the repository root. Do not run packaging while the original trainer holds
its writer lock. No active Python trainer was observed during this preparation.

```powershell
python -B -m tools.cloud.bundle inventory --report logs/cloud-inventory.json
python -B -m tools.cloud.validate --output logs/cloud-resume-audit.json
python -B -m tools.cloud.bundle create --destination logs/cloud-bundle-001
python -B -m tools.cloud.bundle verify --root logs/cloud-bundle-001
python -B -m tools.cloud.bundle command
```

Use a **new** bundle directory each time. It contains the experiment (including partial
attempts), every referenced model/Adam/replay/archive dependency, anchor and optional
tactical banks, frozen-roster manifests and project source/tests. The manifest records
file sizes and SHA-256, completed round and Git base revision; dirty/new migration source
is included and hashed. `.git`, credentials, local configuration, ignored unrelated
datasets and Windows native binaries are excluded. Source and destination are checked
after copying; nothing overwrites the source. Review the inventory before any upload.

## Linux image and verification gate

```sh
docker build --platform linux/amd64 -f scripts/cloud/Dockerfile -t tetris-guide50:cloud .
```

The authored recipe uses Python 3.13.11, PyTorch 2.9.1 CUDA 12.8 wheels, NumPy 2.2.6,
TensorBoard 2.20.0 and C++17/GCC. CUDA runtime libraries come from PyTorch wheels;
the native search extension is CPU C++, so it needs g++, not nvcc. It rebuilds ABI 9
from source and runs native search tests during build. The runtime wrapper rebuilds
the library in the working bundle as well. Python dependencies live outside `/workspace`.
No FP16, TF32 override or search-precision change is introduced.

Direct dependencies are pinned in `scripts/cloud/requirements-linux.txt`. The base
tag and apt/transitive dependencies are **not yet an immutable lock**: before production,
build once, save `/opt/python-environment.txt`, pin the base digest and deploy the
built image by digest. A repeat build against evolving registries is not claimed to
be byte reproducible. Docker is unavailable in the current Windows environment;
the Linux image build and Linux CUDA execution are unverified.

Before approving the eight-round continuation, test the image on a disposable local
copy: full regression suite, `tools.cloud.validate`, frozen Guide50 profile and
native parity tests. Then perform a separately approved bounded cloud smoke with
real storage, S3 retrieval and automatic stop. A mock API test cannot establish
provider permissions, mount behavior, driver compatibility or actual billing cessation.

## Persistent layout

Suggested network volume layout (choose an S3-supported datacenter):

```text
/workspace/tetris/
  input/                 immutable verified uploaded bundle
  work/                  independent COPY of input, never hardlinks
  exports/objects/       SHA-256-addressed artifact copies
  exports/snapshots/     immutable manifests
  exports/latest.json    atomically published snapshot pointer
  run.json               non-secret runtime plan
```

The working repository, model checkpoints, JSON logs, stdout and TensorBoard events
are already on network storage throughout training. Final confirmation results from
the existing runner serve as the final evaluation artifacts. Additional benchmarks
should write below `work/cloud-results/` to join exports. The exporter includes all
input dependencies plus experiment output and `cloud-results`, so snapshots contain
weights, Adam, replay, archives, anchor data, source and logs needed to resume.

Periodic exports snapshot committed rounds only, validate resume dependencies and
publish the manifest last. Final exports also preserve incomplete attempts. Objects
are deduplicated by SHA-256. Nothing prunes older artifacts or deletes volumes.
These are recovery copies **on the same volume**, not protection against volume loss;
download a second copy to Windows or another independent store for disaster recovery.

## Unattended launch and shutdown

No resource creation is implemented. After explicit approval, configure a **single
Secure Cloud Pod**, network volume in the same datacenter, a CUDA 12.8-compatible
host, the built image digest, and the image entrypoint. It runs the supervisor under
`tini` as the main container process. Do not replace it with a sleep/Jupyter entrypoint.

At creation, require these provider lifecycle fields:

```json
{
  "locked": false,
  "stopAt": "REPLACE-WITH-APPROVED-UTC-DEADLINE",
  "restarts": {"policy": "NEVER", "terminateOnExit": false},
  "mounts": {"network": [{"volumeId": "VOLUME_ID", "path": "/workspace"}]}
}
```

Copy `scripts/cloud/run.example.json` to `/workspace/tetris/run.json` and fill its
Pod/volume ids, billing start timestamp, absolute deadline, runtime, approved all-in
hourly ceiling and budget. Placeholder budgets deliberately fail. `RUNPOD_POD_ID`
must match the plan. Supply `RUNPOD_API_KEY` through the Pod secret environment with
read/stop permissions; MCP OAuth on the laptop is **not** a cloud runtime credential.
Never place tokens in the plan, Dockerfile, source or command-line arguments.

The supervisor reads back provider lifecycle, lock, network mount and live compute
price before launching. It verifies the bundle and expected completed round, rebuilds
the saved CLI and invokes `rl.pbt.run_az_ranked_pbt` through its Linux preflight wrapper.
It does not extend the deadline or change server configuration. A fresh independent
copy of the input is required for its first-run manifest check. To resume after a
cloud interruption, inventory/package the recovered work tree into a new bundle and
set `expected_completed` to that bundle's committed round; do not reuse a stale manifest.

The stop deadline is the earliest of absolute deadline, billing start + runtime,
and billing start + budget/hourly ceiling. Training ends before it by an export
reserve (600 seconds suggested; minimum 120). Include startup and export time in
the budget. This is a conservative **rate-based estimate**, not a live account billing
limit. It excludes continuing storage charges after shutdown and cannot cap other Pods.
Reserve additional margin for provider stop latency and fees.

Success, nonzero child exit, SIGTERM/SIGINT and time/budget limits all trigger process
group termination if needed, metrics flush, bounded final export and the Pod stop API.
Export failures do not leave compute running. Read-back/retry checks the stopped state
where the container survives long enough to observe it. Training children do not inherit
the Runpod/S3 credentials. Per-round backups are separate processes, so slow storage
does not block the supervisor's runtime checks.

The **independent watchdog is Runpod's provider-side `stopAt`**, plus `NEVER` restart
policy on container exit. It works with the laptop offline and covers a killed
supervisor or stuck container. No additional paid watchdog is deployed. Runpod documents
stop timing as usually within about 90 seconds, not an instantaneous billing cutoff.
API outages, a changed/locked Pod, host failure or filesystem failure can still prevent
timely shutdown/export; no script can guarantee data export after SIGKILL or hardware loss.
Already committed files remain on the network volume. Check stopped status externally
after the first real smoke. Every start must supply a new `stopAt`, because stops clear it.

## TensorBoard

```powershell
python -B -m tools.cloud.metrics --experiment logs/az-v21-pbt-guide50 --output logs/guide50-tensorboard
tensorboard --logdir logs/guide50-tensorboard --host 127.0.0.1
```

The supervisor runs the importer with `--watch`. New collection `progress.json` files
report actual update losses and collection/replay/update timings; completed logs report
performance and PBT lineage. Historical logs recover metrics that were actually saved;
old optimizer losses were console-only and cannot be reconstructed from missing data.
No Elo estimate is invented from panel win rates. Use the existing independent ladder
for the 2500 Elo goal; generated APP remains distinct from sent APP.

Import cursors avoid ordinary re-imports. A crash between event flush and cursor commit
can duplicate the last points; use a new event directory for a clean rebuild. Attempt
numbers are separate tags so failed-attempt metrics are not conflated. Serve TensorBoard
through authenticated SSH tunneling or inspect downloaded events locally, not an open
unauthenticated public port. No TensorBoard listener is started by the supervisor.

## Throughput investigation

```powershell
python -B -m tools.cloud.profile --output logs/new-frozen-profile.json --device cuda --workers 1 2 --batch-leaves 8 16 --games 2 --cap 8
```

This runs frozen matched games, hashes board/visit/action trajectories and records time
and PyTorch peak allocated memory. It does not train. The original collector remains
sequential. Native MCTS already batches leaves per decision; cross-game inference serving
would require scheduling independent callbacks and preserving per-game RNG and ordering.

On the local RTX 4050 laptop, tiny 2-game/8-placement CUDA diagnostics including process
startup took 11.86s (1 worker, batch 8) versus 11.37s (2 workers, batch 8). Trajectory hashes
matched between worker counts. Batch 16 took 10.86s/12.09s and **changed trajectories**;
it is not a semantics-preserving initial migration. These short results do not establish
cloud scaling or strength. Peak PyTorch allocation was about 70 MiB per worker for these
small inference games, excluding CUDA context, reserved memory, training and long games.

Independent PBT slots could use spawned processes with the round teacher, opponent panel,
archive and donor selection frozen until a coordinator barrier. They cannot safely share
the current global PyTorch seed/model objects through threads. Each process needs its own
Adam, learner, teacher, DQN guide and anchor memory; inference contention and CPU allocation
must be profiled on the selected cloud GPU. Parallel **training** workers and a central
inference service are intentionally not activated/implemented in this initial migration.
The process-based frozen collection benchmark is the runnable investigation harness.

An opt-in `TETRIS_REPLAY_CACHE_MB=256` bounds a per-slot decoded replay LRU. It still
hashes every shard on every read, preserves sampling order and does not change replay
ratios. Default 0 keeps the original mode. On 897 positions, the warm pass was 4.4ms
versus 313ms without caching (~72x for that decode step, **not training overall**), using
about 24 MiB of estimated cache memory. Measure before enabling it on the cloud run.

## Windows retrieval without a GPU

Runpod's S3-compatible storage API uses **separate S3 credentials**, not the MCP OAuth
token or Runpod control-plane API key. Set them privately in an AWS named profile, e.g.
`aws configure --profile runpod-s3`, or through the standard AWS credential environment.
Do not paste credentials into chat or JSON configuration. Install `boto3==1.35.99` in
the Windows interpreter used for download. No Runpod CLI/Flash installation is needed.

Copy `scripts/cloud/download.example.json` outside source control and fill the supported
datacenter endpoint, datacenter region, volume id as bucket, `tetris/exports` prefix and
local destination. Endpoint spelling must come from the official datacenter table.

```powershell
python -B -m tools.cloud.download --config C:/private/runpod-download.json
# Optional: register only after reviewing the task, with the same configured interpreter.
powershell -NoProfile -File scripts/cloud/register_download_task.ps1 -Config C:/private/runpod-download.json
```

The downloader verifies the manifest and every object's SHA-256, uses partial files,
rejects traversal/Windows reserved paths, resumes complete matching files and refuses
to overwrite conflicting local checkpoints. Each snapshot gets a separate local folder.
Task Scheduler checks at logon and every 15 minutes while that user is signed in, uses
network availability and StartWhenAvailable, and prevents overlapping downloads. It
does not wake a powered-off laptop or require it during training. Registration is
opt-in and was **not** performed. No GPU is started for retrieval. If the final export
was interrupted, `latest.json` points to the last complete snapshot; the working files
also remain on the volume and can be inspected using S3.

## Storage and verification evidence

The initial measured input was 359,460,901 bytes (~343 MiB), before later additions to
migration docs/tests. Round 1 used 115,944,176 bytes; Round 2 used 117,888,095 bytes;
the partial Round 3 used 194,891 bytes. At the same artifact rate, eight rounds plus
fixed inputs approach **1 GiB**; working copy, input and deduplicated backup copies
need roughly **2–3 GiB** before logs, retries and larger/longer trajectories. This is
an extrapolation, not a fixed bound. A **20 GB network volume** provides useful headroom;
10 GB may suffice at the observed rate. Allocate container disk separately (suggest
30 GB for the Python/CUDA image and build space). Monitor free space and do not delete
volumes automatically. Storage remains billable after compute stops.

Local evidence under ignored `logs/`:

- `cloud-migration-inventory.json`: dependency sizes/hashes; population SHA-256
  `45d3d3d3130cde2c099316ac2f3799b74993ee40bcf0817a0df526b8b9f656de`.
- `cloud-migration-resume-audit.json`: six model/Adam loads, sample replay decoding,
  4,000 train / 500 validation / 500 test anchors, six fixed CNNs.
- `cloud-migration-profile.json`, `cloud-migration-profile-cuda.json`: measured frozen
  CPU/CUDA collection and replay-cache timings. CUDA diagnostic completed all four
  arms; PowerShell wrapped TensorFlow stderr notices as NativeCommandError in its text
  redirect, while the final structured benchmark JSON was fully produced.
- `cloud-migration-tensorboard`: 162 historical scalar tags verified by the event reader.
- `cloud-migration-tests.txt`: isolated integrity, resume, mocked stop/retry/failure,
  export/download and metrics tests. See the final test report for the final count.

The initial full suite ran 406 tests: 405 passed; the untouched
`test_rating.RatingTests.test_incremental_round_robin` failed (expects 10 pair blocks,
current default planner produces 5). Its isolated rerun reproduces the failure;
the test assumes a full round-robin but the current planner defaults to a sparse
schedule. This migration does not change rating semantics to make that test pass.
Run the full suite again after edits; record its result, not merely the initial count.

## Remaining manual gates

1. Review the branch and local reports; resolve/accept the pre-existing rating test issue.
2. Build/test Linux image, freeze its digest/environment and test target-GPU compatibility.
3. Approve exact GPU, datacenter, volume size, live prices, maximum dollars and deadline.
4. Only then provision/upload, configure S3 and runtime secrets, fill ids/timestamps and
   verify provider lifecycle and mount fields. Never delete the network volume.
5. Approve/run a short real cloud storage/shutdown/retrieval smoke before the long resume.
6. Start Round 3 only after those gates pass; laptop can then remain offline.

Official sources read for this implementation:
[agent setup](https://agents.runpod.io/),
[Pod lifecycle controls](https://docs.runpod.io/pods/pod-lifecycle),
[Pod management](https://docs.runpod.io/pods/manage-pods),
[S3-compatible API](https://docs.runpod.io/storage/s3-api),
[REST v2 schema](https://api.runpod.io/v2/openapi.json),
[PyTorch 2.9.1 CUDA installation](https://pytorch.org/get-started/previous-versions/).
