"""Small dependency-free file integrity helpers."""
import hashlib
import json
import os
from pathlib import Path
import uuid

from tetris_ai.portable_paths import relative_path


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('x', encoding='utf8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def inside(root, name):
    root = Path(root).resolve()
    path = root / relative_path(name)
    if not path.resolve().is_relative_to(root):
        raise ValueError('Path escapes root')
    # Symlinks in bundles/exports must never pull in unrelated files.
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and p.is_relative_to(root)):
        raise ValueError('Symlinks are not portable artifacts')
    return path


def file_record(root, path):
    path = Path(path)
    return dict(path=path.relative_to(root).as_posix(), size=path.stat().st_size,
                sha256=sha256(path))


def verify_files(root, records):
    seen = set()
    for item in records:
        name = relative_path(item['path'])
        if name.casefold() in seen:
            raise ValueError('Duplicate or Windows case-colliding artifact')
        seen.add(name.casefold())
        path = inside(root, name)
        if not path.is_file() or path.stat().st_size != item['size'] or sha256(path) != item['sha256']:
            raise ValueError(f'Integrity failure: {name}')
