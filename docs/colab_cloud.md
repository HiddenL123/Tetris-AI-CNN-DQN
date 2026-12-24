# Guide50 on Google Colab

The Colab backend is an interactive notebook, not a Runpod deployment.
No paid resources, API credentials, remote workers, keepalive scripts or account
rotation are required. Free GPU availability, VM lifetime and idle limits vary.
See [Colab FAQ](https://research.google.com/colaboratory/faq.html).
Free sessions cannot guarantee continued execution after the browser/laptop
disconnects. Pro+ background execution is subject to its limits and compute units.

## Windows preparation

Stop the original trainer at the completed round boundary. Check that no other
process holds the original experiment writer lock. Pull this branch, then run
from the repository root:

```powershell
git pull --ff-only
python -B -m unittest discover -s tests -p "test_cloud_colab.py" -v
python -B -m tools.cloud.bundle create --destination logs/colab-input-r2
python -B -m tools.cloud.bundle verify --root logs/colab-input-r2
python -B -m tools.cloud.colab pack --bundle logs/colab-input-r2 --destination logs/round2.zip
```

Use new output names if those paths already exist. The pack command prints the
ZIP SHA-256. Keep the original bundle and local experiment; do not edit their
manifests. Review the bundle inventory before uploading your private project data.

## Notebook

1. Create a private folder MyDrive/TetrisPBT in Google Drive.
2. Upload logs/round2.zip to it; retain its SHA-256.
3. Open tools/cloud/colab.ipynb from the local repository in Colab via File >
   Upload notebook. A private GitHub repository is not needed inside the VM.
4. Choose Runtime > Change runtime type > GPU (not TPU). Mount Drive when prompted.
5. Paste the initial SHA-256 into the first cell. Run setup cells in order.
6. The notebook restores the latest published archive or the initial bundle.
   It creates an isolated Linux virtual environment with PyTorch 2.9.1/cu128 and
   the existing pinned direct dependencies, rebuilds the CPU C++ search library,
   runs native tests and audits the checkpoint on CPU.
7. Run the training cell. TARGET_ROUND=9 and SESSION_ROUNDS=1 by default.
   Repeat the training cell if the current session has enough runtime.
   In a fresh VM rerun setup; it resumes from the newest verified Drive receipt.

The training runner's optional on_round callback executes after the atomic
population commit, before another round starts. It is not a training hyperparameter.
No change to seed allocation, optimizer state, guide, replay or selection.
A session pause skips final confirmation until the actual target round. At round 9,
the final benchmark runs and a second, final ZIP includes confirmation results.
If the final benchmark is interrupted, restore the round 9 nonfinal snapshot
and run the same training cell to finish confirmation without retraining round 9.

## Persistence and failure behavior

All training and native code execute from /content SSD, not the mounted Drive.
Each completed round is copied into an immutable full ZIP with a per-file manifest.
The existing cloud exporter verifies referenced dependencies. The ZIP is verified
locally and on Drive before a small JSON receipt is published. An incomplete ZIP
without a receipt is ignored. The newest receipt is used; a corrupt newest archive
fails closed rather than silently restoring an older checkpoint.

This design is single-writer: do not run another Colab instance or Runpod against
the same snapshot folder. Google Drive is not a transactional distributed filesystem;
receipt publication is best effort and Drive may buffer uploads. Check Drive's
web interface before deleting a VM and keep an independent copy of important results.
No old snapshots are automatically deleted. If upload fails, stop and diagnose;
the last successfully published round is still recoverable. Uncommitted rounds
restart from their beginning. There is no mid-round or mid-slot resume.

Initial bundle ~343 MiB; at the observed ~112 MiB per round, seven cumulative
round ZIPs plus the final ZIP and initial input may occupy roughly 7–8 GiB.
This estimate depends on future replay lengths and retries. Ensure sufficient
Drive quota (shared with other Google services) and local VM disk for the
environment, working tree, export staging and temporary ZIPs. Do not upload
credentials or share the Drive folder publicly.

Historical TensorBoard scalars can be rebuilt from restored JSON. Final ZIP
includes TensorBoard events and the Colab validation report. Console logs
and uncommitted metrics may disappear with the VM. During training use the
notebook cell output; there is no public monitoring server.

## Retrieve results on Windows

Download the selected ZIP and its matching JSON receipt from Drive (or use
your own Drive desktop sync). Extract to a NEW directory, not the old training tree:

```powershell
$receipt = Get-Content "C:/path/to/round009-REPLACE.json" -Raw | ConvertFrom-Json
python -B -m tools.cloud.colab unpack --archive "C:/path/to/$($receipt.archive)" --sha256 $receipt.sha256 --destination logs/colab-return-r9
```

The recovered tree has the full experiment, source, checkpoints, optimizer and
replay history. Its initial migration-manifest is historical provenance, not a
manifest of the now-updated population; verify using the Colab ZIP receipt.
Run from the recovered tree to resume locally. Do not replace the original
training directory. If switching back to Runpod, repackage the recovered
source/data using a proper Git working tree and the existing verified bundle
procedure rather than treating the initial manifest as current.

## Validation gate

Run test_cloud_colab.py locally before upload. The notebook checks CUDA
availability and the pinned environment before training. This implementation
has not yet been run in a real Colab GPU session; wheel installation, driver
compatibility, Drive persistence and actual training throughput remain
unverified. Test the first session and inspect its published archive before
relying on it for subsequent rounds. No automatic paid upgrades.
