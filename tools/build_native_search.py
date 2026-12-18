"""Build the optional search module using a local Zig C++ driver or system C++ compiler."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import os
import shutil
import subprocess
from pathlib import Path

from tetris_ai.native_search import SOURCE, library_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', help='Path to zig, clang++ or g++')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    local = root / '.build-tools' / 'ziglang' / ('zig.exe' if os.name == 'nt' else 'zig')
    compiler = args.compiler or (str(local) if local.is_file() else None)
    compiler = compiler or shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        parser.error('Install a C++ compiler, or: python -m pip install --target .build-tools ziglang==0.13.0')
    command = [compiler]
    if Path(compiler).stem == 'zig':
        command.append('c++')
    command += ['-std=c++17', '-O3', '-shared', str(SOURCE), '-o', str(library_path())]
    if os.name != 'nt':
        command.append('-fPIC')
    env = os.environ.copy()
    env['ZIG_GLOBAL_CACHE_DIR'] = str(root / '.build-tools' / 'zig-cache')
    subprocess.run(command, check=True, env=env)
    print('Built', library_path())


if __name__ == '__main__':
    main()
