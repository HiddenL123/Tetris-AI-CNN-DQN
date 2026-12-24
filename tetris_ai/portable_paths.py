"""Interpret serialized relative Windows paths without rewriting archived bytes."""
from pathlib import PurePosixPath, PureWindowsPath

PATH_KEYS = frozenset(('path', 'state', 'output', 'guide_champion', 'anchor_bank',
                       'tactical_bank', 'tactical_confirm_bank', 'file'))


def relative_path(value):
    text = str(value).replace('\\', '/')
    path = PurePosixPath(text)
    if not text or path.is_absolute() or PureWindowsPath(text).drive or '..' in path.parts:
        raise ValueError(f'Expected portable repository-relative path: {text}')
    return path.as_posix()


def normalize_paths(value, key=None):
    """Only schema path fields change; names, hashes and numeric protocol stay exact."""
    if isinstance(value, dict):
        return {k: normalize_paths(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_paths(v, key) for v in value]
    if isinstance(value, str) and key in PATH_KEYS:
        return value.replace('\\', '/')
    return value
