# Preserved models

`manifest.json` indexes named model weights and, when available, their full replay/optimizer training states. Each entry records its source, SHA-256 and size. Files are immutable hard links on this drive: deleting the original pathname does not delete the archived data, but editing either link in place would modify both. Always train/save into a new run directory; never write to an archived file. This is an archive, not a backup against disk failure.

Add a uniquely named snapshot:

```powershell
python -m scripts.model_archive --add descriptive_name --weights logs/example/model_final.pth --checkpoint logs/example/checkpoint_latest.pt --notes "Selection evidence and limitations"
```

Omit `--checkpoint` for weights-only models. Only supply a full state that belongs to the corresponding weight snapshot; historical weights do not recreate historical replay/Adam state.

Periodically preview cleanup of a specific completed experiment:

```powershell
python -m scripts.model_archive --cleanup-run logs/completed-experiment
```

Inspect that run's `model_cleanup_plan.json`, then add `--apply` to perform it. The script verifies the archive, accepts only completed or explicitly stopped-early runs with no active consumers, and deletes only unprotected `model*.pth` / `checkpoint*.pt`. Archived source files and `sources/`, `opponents/`, `repertoire/` remain protected. Failed/running runs are rejected. It retains code, configs, evaluations, traces and TensorBoard logs. Never target all of `logs/`; archive chosen models before cleaning each completed experiment. No unattended calendar-based cleanup is installed.
