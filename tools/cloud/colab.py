"""Interactive Colab continuation: verified ZIP snapshots, no Runpod API or keepalive."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

from .bundle import resume_arguments, references
from .common import atomic_json, inside, sha256, verify_files
from .export import snapshot
from tetris_ai.portable_paths import normalize_paths, relative_path

MANIFEST = 'colab-manifest.json'


def archive(destination, records, manifest, source):
    """ZIP_STORED: existing NPZ/checkpoint data is mostly compressed already."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with zipfile.ZipFile(tmp, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for item in records:
                name = relative_path(item['path'])
                if name == MANIFEST:
                    raise ValueError('Reserved manifest name')
                p = source(item)
                if p.stat().st_size != item['size'] or sha256(p) != item['sha256']:
                    raise ValueError('Artifact changed: '+name)
                z.write(p, name)
            z.writestr(MANIFEST, json.dumps(manifest, allow_nan=False))
        # Verify archive contents, not merely original source files.
        with zipfile.ZipFile(tmp) as z:
            import hashlib
            for item in records:
                with z.open(item['path']) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                        raise ValueError('Archive content mismatch: '+item['path'])
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def pack(bundle, destination):
    root = Path(bundle).resolve()
    manifest = json.loads((root/'migration-manifest.json').read_text())
    verify_files(root, manifest['files'])
    from .common import file_record
    records = manifest['files'] + [file_record(root, root/'migration-manifest.json')]
    meta = dict(schema=1, completed=manifest['completed'], experiment=manifest['experiment'],
                final=False, files=records)
    return archive(destination, records, meta, lambda r: inside(root,r['path']))


def restore_zip(archive_path, destination, expected_sha=None):
    root = Path(destination).resolve()
    if root.exists():
        raise FileExistsError('Restore into a new directory: '+str(root))
    if expected_sha and sha256(archive_path) != expected_sha:
        raise ValueError('Archive SHA-256 mismatch')
    with zipfile.ZipFile(archive_path) as z:
        meta = json.loads(z.read(MANIFEST))
        if meta['schema'] != 1:
            raise ValueError('Unsupported Colab archive')
        records = meta['files']
        names = [relative_path(r['path']) for r in records]
        if (len(set(n.casefold() for n in names)) != len(names) or MANIFEST in names
                or sorted(z.namelist()) != sorted(names+[MANIFEST])):
            raise ValueError('Invalid archive members')
        root.mkdir(parents=True)
        # Do not use extractall: only exact verified manifest entries may be written.
        for item, name in zip(records, names):
            p = inside(root, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            if z.getinfo(name).file_size != item['size']:
                raise ValueError('Archive size mismatch')
            with z.open(name) as src, p.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        verify_files(root, records)
        state = normalize_paths(json.loads(inside(root,meta['experiment']+'/population.json').read_text()))
        if state['completed'] != meta['completed']:
            raise ValueError('Round mismatch')
        for name, digest in references(state):
            if sha256(inside(root,name)) != digest:
                raise ValueError('Resume dependency mismatch: '+name)
    return meta


def latest(store):
    """Receipts are publication markers. Never silently roll back a corrupt latest."""
    store = Path(store)
    receipts = []
    for path in store.glob('round*.json'):
        r = json.loads(path.read_text())
        if r['schema'] != 1 or r['archive'] != path.with_suffix('.zip').name:
            raise ValueError('Invalid receipt: '+str(path))
        receipts.append(r)
    return max(receipts, key=lambda r:(r['completed'],r['final'],r['created'])) if receipts else None


def restore_latest(store, destination, initial, initial_sha=None):
    r = latest(store)
    if r is None:
        return restore_zip(initial,destination,initial_sha)
    # Copy one large archive to local SSD; avoid thousands of Drive reads.
    with tempfile.TemporaryDirectory() as d:
        local = Path(d)/'snapshot.zip'
        shutil.copyfile(inside(store,r['archive']),local)
        if local.stat().st_size != r['size']:
            raise ValueError('Snapshot size mismatch')
        meta = restore_zip(local,destination,r['sha256'])
    if (meta['completed'],meta['final']) != (r['completed'],r['final']):
        raise ValueError('Receipt mismatch')
    return meta


def publish(root, experiment, store, *, final=False):
    root, store = Path(root).resolve(), Path(store).resolve()
    store.mkdir(parents=True,exist_ok=True)
    state = json.loads(inside(root,experiment+'/population.json').read_text())
    old = latest(store)
    if old and (old['completed'] > state['completed'] or
                (old['completed']==state['completed'] and old['final'] and not final)):
        raise RuntimeError('Drive contains newer progress; restore it first')
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d)/'objects-cache'
        name = snapshot(root,experiment,cache,final=final)
        meta = json.loads(inside(cache,name).read_text())
        records = [{k:v for k,v in r.items() if k!='object'} for r in meta['files']]
        meta['files'] = records
        filename = f"round{meta['completed']:03d}-{uuid.uuid4().hex}.zip"
        local = archive(Path(d)/filename,records,meta,lambda r: inside(cache,'objects/'+r['sha256']))
        digest = sha256(local)
        # Unique archive name; publish receipt only after read-back verification.
        target = inside(store,filename)
        shutil.copyfile(local,target)
        if target.stat().st_size != local.stat().st_size or sha256(target)!=digest:
            raise RuntimeError('Drive snapshot verification failed')
        r = dict(schema=1,archive=filename,sha256=digest,size=local.stat().st_size,
                 completed=meta['completed'],final=final,created=time.time())
        atomic_json(target.with_suffix('.json'),r)
    print('DRIVE_COMMITTED',r['completed'],filename,'final',final,flush=True)
    return r


def train(root, store, rounds, session_rounds):
    import torch
    from rl.pbt.run_az_ranked_pbt import parse_args, run
    from curriculum.distillation.run_dynamic_policy import engine
    from .metrics import update
    from torch.utils.tensorboard import SummaryWriter
    root, store = Path(root).resolve(), Path(store).resolve()
    os.chdir(root)
    initial=json.loads((root/'migration-manifest.json').read_text())
    experiment=initial['experiment']
    state=normalize_paths(json.loads(inside(root,experiment+'/population.json').read_text()))
    old=latest(store)
    if old and old['completed']!=state['completed']:
        raise RuntimeError('Restore latest snapshot before continuing')
    if old and old['final'] and old['completed']==rounds:
        print('Already completed, including confirmation.')
        return
    if not torch.cuda.is_available() or torch.__version__.split('+')[0]!='2.9.1' or torch.version.cuda!='12.8':
        raise RuntimeError('Expected CUDA GPU and PyTorch 2.9.1 / CUDA 12.8')
    subprocess.run([sys.executable,'-B','-m','tools.build.build_native_search','--compiler','g++'],check=True)
    engine()
    a=parse_args(resume_arguments(state,rounds=rounds))
    torch.set_num_threads(a.threads)
    limit=state['completed']+session_rounds
    events=root/'cloud-results'/'tensorboard'
    events.mkdir(parents=True,exist_ok=True)
    def metrics():
        with SummaryWriter(str(events)) as writer:
            update(Path(experiment),events,writer)
    def committed(s):
        metrics()
        publish(root,experiment,store)
        return s['completed']<limit
    run(a,on_round=committed)
    state=json.loads(inside(root,experiment+'/population.json').read_text())
    if state['completed']==rounds:
        metrics()
        publish(root,experiment,store,final=True)
    else:
        print('SESSION_PAUSED',state['completed'],'next',state['completed']+1,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('pack');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--destination',type=Path,required=True)
    q=sub.add_parser('restore');q.add_argument('--store',type=Path,required=True);q.add_argument('--destination',type=Path,required=True);q.add_argument('--initial',type=Path,required=True);q.add_argument('--initial-sha')
    q=sub.add_parser('unpack');q.add_argument('--archive',type=Path,required=True);q.add_argument('--destination',type=Path,required=True);q.add_argument('--sha256',required=True)
    q=sub.add_parser('train');q.add_argument('--root',type=Path,required=True);q.add_argument('--store',type=Path,required=True);q.add_argument('--rounds',type=int,default=9);q.add_argument('--session-rounds',type=int,default=1)
    a=p.parse_args()
    if a.action=='pack':
        path=pack(a.bundle,a.destination);print(path,sha256(path))
    elif a.action=='restore':
        meta=restore_latest(a.store,a.destination,a.initial,a.initial_sha)
        print('RESTORED_ROUND',meta['completed'],'final',meta['final'])
    elif a.action=='unpack':
        meta=restore_zip(a.archive,a.destination,a.sha256)
        print('RESTORED_ROUND',meta['completed'],'final',meta['final'])
    else:
        if min(a.rounds,a.session_rounds)<1:p.error('Positive round limits required')
        train(a.root,a.store,a.rounds,a.session_rounds)


if __name__=='__main__':main()
