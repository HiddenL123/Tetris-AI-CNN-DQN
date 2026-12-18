"""Immutable best-model archive and explicit cleanup of completed experiment artifacts."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import os
from pathlib import Path
from rl.experiments.run_opponent_pilot import ROOT,write_json

ARCHIVE=ROOT/'best_models'


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def add(name,weights,checkpoint=None,notes=''):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Use a simple unique archive name')
    ARCHIVE.mkdir(exist_ok=True);manifest=ARCHIVE/'manifest.json'
    records=json.loads(manifest.read_text()) if manifest.exists() else {}
    if name in records:raise ValueError('Archive entry exists; never overwrite champions')
    sources={'weights':Path(weights).resolve()}
    if checkpoint:sources['training_state']=Path(checkpoint).resolve()
    if any(not p.is_file() or not p.is_relative_to(ROOT) for p in sources.values()):raise ValueError('Expected workspace files')
    folder=ARCHIVE/name;folder.mkdir(exist_ok=False)
    entry=dict(notes=notes,files={})
    for kind,source in sources.items():
        target=folder/('model.pth' if kind=='weights' else 'checkpoint.pt')
        # Same-volume hard links allocate no second copy. Treat archive files as immutable.
        os.link(source,target)
        sha=digest(source)
        if digest(target)!=sha:raise RuntimeError('Archive verification failed')
        entry['files'][kind]=dict(path=str(target.relative_to(ROOT)),source=str(source.relative_to(ROOT)),
            sha256=sha,bytes=target.stat().st_size,storage='hardlink')
    records[name]=entry;write_json(manifest,records)
    return entry


def cleanup(run,apply=False):
    import psutil
    run=Path(run).resolve();logs=ROOT/'logs'
    if run==logs or not run.is_relative_to(logs):raise ValueError('Name a specific completed experiment under logs')
    status=run/'status.json'
    if not status.is_file() or json.loads(status.read_text()).get('status') not in ('complete','stopped_early'):
        raise ValueError('Run must be complete or explicitly stopped early')
    # The launching shell necessarily contains the cleanup command/path; it is
    # not an independent consumer of the experiment's model files.
    own_chain={os.getpid(),*(p.pid for p in psutil.Process().parents())}
    for p in psutil.process_iter(['cmdline']):
        if p.pid in own_chain:continue
        command=' '.join(p.info['cmdline'] or []).replace('\\','/').lower()
        if str(run).replace('\\','/').lower() in command or str(run.relative_to(ROOT)).replace('\\','/').lower() in command:
            raise ValueError('A process still references this run')
    records=json.loads((ARCHIVE/'manifest.json').read_text());protected=set()
    for entry in records.values():
        for item in entry['files'].values():
            archived=ROOT/item['path']
            if not archived.is_file() or digest(archived)!=item['sha256']:raise ValueError('Archive missing or modified')
            protected.add((ROOT/item['source']).resolve())
    candidates=[]
    for p in run.rglob('*'):
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(run):continue
        if {'repertoire','opponents','sources'} & set(p.parts):continue
        if p.resolve() in protected:continue
        if not ((p.name.startswith('model') and p.suffix=='.pth') or (p.name.startswith('checkpoint') and p.suffix=='.pt')):continue
        candidates.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size))
    report=dict(run=str(run.relative_to(ROOT)),applied=apply,files=candidates,
        candidate_bytes=sum(x['bytes'] for x in candidates),
        note='Only model/checkpoint files. Archived sources, opponent pools, source folders, results and logs excluded. Hard links may reduce actual space recovered.')
    write_json(run/'model_cleanup_plan.json',report)
    if apply:
        for item in candidates:
            path=(ROOT/item['path']).resolve()
            if not path.is_relative_to(run) or path in protected:raise ValueError('Unsafe deletion target')
            path.unlink()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--add');p.add_argument('--weights',type=Path);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--notes',default='');p.add_argument('--cleanup-run',type=Path);p.add_argument('--apply',action='store_true')
    a=p.parse_args()
    if a.add:
        if not a.weights:p.error('--add requires --weights')
        print(json.dumps(add(a.add,a.weights,a.checkpoint,a.notes),indent=2))
    elif a.cleanup_run:print(json.dumps(cleanup(a.cleanup_run,a.apply),indent=2))
    else:p.error('Choose --add or --cleanup-run')
