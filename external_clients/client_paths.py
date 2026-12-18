"""Local paths for external-client data, kept apart from training logs."""
from pathlib import Path
import argparse
import re
from datetime import datetime

ROOT = Path('client_data')
CLIENTS = ('jstris', 'tetrio')


def client_name(client):
    if client not in CLIENTS:
        raise ValueError('Unknown external client: '+str(client))
    return client


def calibration_path(client):
    return ROOT / (client_name(client)+'-calibration.json')


def session_path(client, debug=False):
    prefix = client_name(client)+'-visual-'+('debug-' if debug else '')
    return ROOT / (prefix+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))


def recordings_path(client):
    return ROOT / (client_name(client)+'-recordings')


def migration_plan(source=Path('logs'), destination=ROOT):
    """Only recognize historical external-client names at the top level.

    Leave model/training artifacts and unrelated files alone. Refuse links and
    collisions rather than overwrite, merge or follow them.
    """
    source,destination=Path(source),Path(destination)
    if source.is_symlink() or destination.is_symlink():
        raise ValueError('Refusing a symlinked migration directory')
    if source.resolve()==destination.resolve():
        raise ValueError('Source and destination must be different')
    if not source.is_dir():
        return []
    pattern=re.compile(r'(?:jstris|tetrio)-(?:visual-\d{8}-\d{6}(?:-\d{6})?|visual-debug-\d{8}-\d{6}(?:-\d{6})?)(?:\.zip)?')
    plan=[]
    for item in sorted(source.iterdir()):
        name=item.name
        if not (pattern.fullmatch(name)
                or name in ('jstris-recordings','tetrio-recordings')
                or re.fullmatch(r'(?:jstris|tetrio)-calibration[^/]*\.json',name)):
            continue
        if item.is_symlink() or not (item.is_dir() or item.is_file()):
            raise ValueError('Refusing unsupported migration item: '+str(item))
        if item.is_dir() and any(p.is_symlink() for p in item.rglob('*')):
            raise ValueError('Refusing directory containing symlinks: '+str(item))
        target=destination/name
        if target.exists() or target.is_symlink():
            raise FileExistsError('Destination already exists: '+str(target))
        plan.append((item,target))
    return plan


def migrate(source=Path('logs'), destination=ROOT, apply=False):
    plan=migration_plan(source,destination)
    for old,new in plan:
        print(f'{old} -> {new}')
    if apply and plan:
        Path(destination).mkdir(parents=True,exist_ok=True)
        for old,new in plan:
            if new.exists() or new.is_symlink():
                raise FileExistsError('Destination already exists: '+str(new))
            old.rename(new)
    print(f'{len(plan)} item(s) '+('moved.' if apply else 'would move. Use --apply to proceed.'))
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='Move old client data after reviewing the dry run')
    args=parser.parse_args()
    migrate(apply=args.apply)


if __name__=='__main__':
    main()
