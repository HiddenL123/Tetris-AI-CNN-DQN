"""Inventory, package and verify a full AZ PBT resume. No network or pickle loading."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from tetris_ai.collection_io import writer_lock
from tetris_ai.portable_paths import normalize_paths, relative_path
from .common import atomic_json, file_record, inside, sha256, verify_files

SOURCE_DIRS = {'tetris_ai', 'tetris_v2', 'rl', 'curriculum', 'evaluation', 'diagnostics', 'tests', 'external_clients',
               'tools', 'scripts', 'docs'}
SOURCE_FILES = {'README.md', 'requirements.txt', 'AGENTS.md', '.dockerignore'}
EXCLUDED = {'.dll', '.so', '.dylib', '.pyc', '.pdb', '.lib', '.exp'}


def references(value):
    if isinstance(value, dict):
        if value.get('path') and value.get('sha256'):
            yield value['path'], value['sha256']
        if value.get('state') and value.get('state_sha256'):
            yield value['state'], value['state_sha256']
        for v in value.values():
            yield from references(v)
    elif isinstance(value, list):
        for v in value:
            yield from references(v)


def inventory(root, experiment):
    root = Path(root).resolve()
    experiment = relative_path(experiment)
    population = inside(root, experiment + '/population.json')
    state = normalize_paths(json.loads(population.read_text(encoding='utf8')))
    identity = state['identity']
    files = set()

    def add(name):
        path = inside(root, name)
        if not path.exists():
            raise FileNotFoundError(name)
        candidates = path.rglob('*') if path.is_dir() else [path]
        for p in candidates:
            if p.is_file() and p.name != 'writer.lock' and not p.name.endswith('.tmp'):
                inside(root, p.relative_to(root).as_posix())
                files.add(p.relative_to(root).as_posix())

    add(experiment)
    for name, expected in references(state):
        p = inside(root, name)
        if sha256(p) != expected:
            raise ValueError(f'Resume dependency changed: {name}')
        add(name)
    for key in ('anchor_bank', 'tactical_bank', 'tactical_confirm_bank', 'guide_champion'):
        if identity.get(key):
            add(identity[key])
    if identity.get('guide_champion') and sha256(inside(root, identity['guide_champion'])) != identity['guide_sha256']:
        raise ValueError('Guide champion changed')
    if identity.get('anchor_fraction'):
        bank = inside(root, identity['anchor_bank'])
        if sha256(bank/'manifest.json') != identity['anchor_manifest']:
            raise ValueError('Anchor manifest changed')
        for item in json.loads((bank/'manifest.json').read_text())['games']:
            if sha256(inside(bank, item['file'])) != item['sha256']:
                raise ValueError('Anchor shard changed')
    if not identity.get('heuristics_only'):
        add('best_models/training_opponents.json')
        add('best_models/manifest.json')
    # Include tracked source and new migration source, never ignored data or user configuration.
    names = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=root).decode().split('\0')
    for name in names:
        if not name:
            continue
        p = Path(name)
        if (p.parts[0] in SOURCE_DIRS or name in SOURCE_FILES) and p.suffix not in EXCLUDED and '__pycache__' not in p.parts:
            add(name)
    records = [file_record(root, inside(root, n)) for n in sorted(files)]
    size = sum(x['size'] for x in records)
    return dict(schema=1, experiment=experiment, completed=state['completed'],
                population_sha256=sha256(population), files=records, bytes=size,
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip())


def create(root, experiment, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Use a new bundle directory')
    # Locks exclude active writers; the original checkpoint is never rewritten.
    with writer_lock(inside(root, relative_path(experiment)+'/writer.lock')):
        report = inventory(root, experiment)
        destination.mkdir(parents=True)
        for item in report['files']:
            target = inside(destination, item['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(root, item['path']), target)
        verify_files(destination, report['files'])
        verify_files(root, report['files'])
        atomic_json(destination/'migration-manifest.json', report)
    return report


def resume_arguments(state, rounds=8):
    """Reconstruct the saved CLI rather than relying on today's defaults."""
    s = normalize_paths(state)
    ident = s['identity']
    derived = {'source', 'cnn', 'historical', 'anchor_manifest', 'guide_sha256', 'guide_scope',
               'tactical_signature', 'tactical_confirm_signature', 'confirmation_extra'}
    args = ['--resume', '--rounds', str(rounds), '--source', ident['source']['path']]
    for key, value in ident.items():
        if key in derived or value is None:
            continue
        flag = '--'+key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                args.append(flag)
        else:
            args.extend([flag, str(value)])
    for flag, entries in [('--historical-az', ident['historical']),
                          ('--confirm-cnn', [e for e in ident['confirmation_extra'] if e['kind']=='cnn']),
                          ('--confirm-az', [e for e in ident['confirmation_extra'] if e['kind']=='az'])]:
        if entries:
            args.extend([flag, *[e['path'] for e in entries]])
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('inventory', 'create', 'verify', 'command'))
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--experiment', default='logs/az-v21-pbt-guide50')
    p.add_argument('--destination', type=Path)
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    if a.action == 'verify':
        result = json.loads((a.root/'migration-manifest.json').read_text())
        verify_files(a.root, result['files'])
    elif a.action == 'create':
        if a.destination is None:
            p.error('--destination required')
        result = create(a.root, a.experiment, a.destination)
    elif a.action == 'command':
        result = resume_arguments(json.loads(inside(a.root,a.experiment+'/population.json').read_text()))
    else:
        with writer_lock(inside(a.root, a.experiment+'/writer.lock')):
            result = inventory(a.root, a.experiment)
    if a.report:
        atomic_json(a.report, result)
    if isinstance(result, dict):
        print(json.dumps({k:v for k,v in result.items() if k!='files'} | {'file_count':len(result['files'])}, indent=2))
    else:
        print(json.dumps(result))


if __name__ == '__main__':
    main()
