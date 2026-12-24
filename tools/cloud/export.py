"""Content-addressed snapshots on the mounted volume; publish manifest last."""
import argparse
import json
from pathlib import Path
import shutil
import time
import uuid

from tetris_ai.portable_paths import normalize_paths, relative_path
from .bundle import references
from .common import atomic_json, inside, sha256


def snapshot(root, experiment, store, *, final=False):
    root, store = Path(root).resolve(), Path(store).resolve()
    experiment = relative_path(experiment)
    if store.is_relative_to(root):
        raise ValueError('Export store must be outside the working repository')
    population = inside(root, experiment+'/population.json')
    population_bytes = population.read_bytes()
    state = normalize_paths(json.loads(population_bytes))
    # Immutable dependencies in the initial bundle include anchors and all opponents.
    initial = json.loads((root/'migration-manifest.json').read_text())
    paths = {x['path'] for x in initial['files']}
    paths.add('migration-manifest.json')
    for name in (experiment, 'cloud-results'):
        directory = inside(root, name)
        if directory.exists():
            paths.update(p.relative_to(root).as_posix() for p in directory.rglob('*') if p.is_file())
    required = dict(references(state))
    paths.update(required)
    objects = store/'objects'
    objects.mkdir(parents=True, exist_ok=True)
    records = []
    for name in sorted(paths):
        path = inside(root, name)
        if path.name=='writer.lock' or path.name.endswith('.tmp'):
            continue
        # During training, only committed rounds and immutable input are snapshotted.
        if not final and name.startswith(experiment+'/round_'):
            number = int(name[len(experiment)+1:].split('_')[1])
            if number > state['completed']:
                continue
        if not final and name.startswith('cloud-results/'):
            continue
        temp = objects/('.'+uuid.uuid4().hex+'.tmp')
        try:
            before = path.stat()
            shutil.copyfile(path, temp)
            after = path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise RuntimeError('File changed during export: '+name)
            digest = sha256(temp)
            if name in required and digest != required[name]:
                raise ValueError('Resume dependency corrupt: '+name)
            target = objects/digest
            if target.exists():
                if sha256(target) != digest:
                    raise ValueError('Backup object corrupt')
            else:
                temp.replace(target)
            records.append(dict(path=name, size=before.st_size, sha256=digest, object='objects/'+digest))
        finally:
            temp.unlink(missing_ok=True)
    if population.read_bytes() != population_bytes:
        raise RuntimeError('Population committed during snapshot; retry')
    included = {r['path'] for r in records}
    if not set(required) <= included:
        raise RuntimeError('Snapshot missing resume dependencies')
    result = dict(schema=1, completed=state['completed'], final=final,
                  files=records, created=time.time(), experiment=experiment)
    name = f'snapshots/round{state["completed"]:03d}-{uuid.uuid4().hex}.json'
    atomic_json(store/name, result)
    atomic_json(store/'latest.json', dict(manifest=name, sha256=sha256(store/name)))
    return name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--experiment',required=True)
    p.add_argument('--store',type=Path,required=True)
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    print(snapshot(a.root,a.experiment,a.store,final=a.final))


if __name__=='__main__':
    main()
