"""Plan or apply a local source-only repository layout migration.
Run from the repository root. No commits, training, or client playback.
"""
import argparse
import re
import subprocess
from pathlib import Path

GROUPS = {
    'tools/benchmarks': ['benchmark_context_spatial','benchmark_pipeline','benchmark_tensor_transfers','benchmark_training'],
    'tools/diagnostics': ['analyze_ppo_lr_sweep','check_gpu','diagnose_fixed_replay','diagnose_ppo_kl','verify_context_spatial'],
    'tools/models': ['convert_onehot','migrate_context_spatial','model_archive'],
    'tools/maintenance': ['backfill_decided_win_rate'],
    'tools/build': ['build_native_search'],
}
BASE = {f'tools/{n}.py':f'{group}/{n}.py' for group,names in GROUPS.items() for n in names}
BASE.update({'tools/jstris_visual.py':'external_clients/jstris_visual.py',
             'tools/visual_gui.py':'external_clients/visual_gui.py',
             'tetris_ai/visual_client.py':'external_clients/visual_client.py'})
OPTIONAL = {
    'external_clients/enable_solo_softdrop.py':['tools/enable_solo_softdrop.py','enable_solo_softdrop.py'],
    'external_clients/garbage_observation.py':['tetris_ai/garbage_observation.py','tools/garbage_observation.py','garbage_observation.py'],
}

def module(path): return path.removesuffix('.py').replace('/','.')

def wrapper(target):
    return ('"""Compatibility entry point; implementation: '+target+'."""\n'
            'import importlib as _importlib\nimport runpy as _runpy\nimport sys as _sys\n'
            'if __name__ == "__main__":\n'
            '    _runpy.run_module('+repr(target)+', run_name="__main__", alter_sys=True)\n'
            'else:\n    _sys.modules[__name__] = _importlib.import_module('+repr(target)+')\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');a=p.parse_args()
    root=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True).strip()).resolve()
    if Path.cwd().resolve()!=root: raise SystemExit('Run from repository root')
    moves=dict(BASE)
    for dst, choices in OPTIONAL.items():
        found=[x for x in choices if Path(x).is_file()]
        if len(found)>1: raise SystemExit(f'Multiple copies of {dst}: {found}; resolve manually')
        if found: moves[found[0]]=dst
    for src,dst in moves.items():
        if not Path(src).is_file(): raise SystemExit(f'Missing expected source: {src}')
        if Path(dst).exists(): raise SystemExit(f'Destination already exists: {dst}')
    raw=subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard'])
    paths=set(x.decode('utf-8') for x in raw.split(b'\0') if x)|set(moves)
    excluded={'datasets','best_models','benchmarks','ratings','logs','external','archive','.git','node_modules'}
    refs={module(s):module(d) for s,d in moves.items() if '/' in s}
    # Replace exact qualified module references and explicit source paths in source/docs.
    pairs=sorted([*refs.items(),*moves.items()],key=lambda z:len(z[0]),reverse=True)
    changes={}; originals={}
    def transform(s):
        for old,new in pairs:
            s=re.sub(r'(?<![\w./])'+re.escape(old)+r'(?![\w/])',lambda _:new,s)
        # Handle package-level imports, including comma-separated import lists.
        for old,new in refs.items():
            pkg,name=old.rsplit('.',1); dest,_=new.rsplit('.',1)
            s=re.sub(r'(?m)^(\s*)from '+re.escape(pkg)+r' import '+re.escape(name)+r'(?=\s*(?:as\b|#|$))',lambda m:m[1]+'from '+dest+' import '+name,s)
        return s
    for path in sorted(paths):
        f=Path(path)
        if not f.is_file() or f.is_symlink() or excluded.intersection(f.parts) or f.suffix not in {'.py','.md','.toml','.ps1','.sh','.yml','.yaml'}: continue
        if f.resolve()==Path(__file__).resolve():continue
        b=f.read_bytes()
        try:s=b.decode('utf-8')
        except UnicodeDecodeError:continue
        # Preserve existing line ending convention.
        crlf='\r\n' in s;s=s.replace('\r\n','\n'); t=transform(s)
        dest=moves.get(path,path)
        if path in moves and dest.startswith('tools/'):
            t=t.replace('.parents[1]','.parents[2]')
        if dest=='external_clients/visual_client.py':
            t=t.replace('from .tetris import','from tetris_ai.tetris import').replace('from .multiplayer import','from tetris_ai.multiplayer import')
        if dest=='external_clients/enable_solo_softdrop.py':
            t=t.replace('tetris_ai/visual_client.py','external_clients/visual_client.py').replace('tools/jstris_visual.py','external_clients/jstris_visual.py')
        if f.name=='test_garbage_observation.py':
            t=t.replace('from garbage_observation import','from external_clients.garbage_observation import')
        if t!=s or dest!=path:
            if f.suffix=='.py':compile(t,dest,'exec')
            changes[dest]=(t.replace('\n','\r\n') if crlf else t).encode('utf-8'); originals[path]=b
    # Preserve external entry points and imports, including mock patch targets.
    for old in ('tools/jstris_visual.py','tools/visual_gui.py','tetris_ai/visual_client.py'):
        changes[old]=wrapper(module(moves[old])).encode()
    for dest in moves.values():
        init=str(Path(dest).parent/'__init__.py').replace('\\','/')
        if not Path(init).exists():changes.setdefault(init,b'"""Repository utilities and client interfaces."""\n')
    # New files must not collide, existing files must be explicitly captured.
    for dest in changes:
        if Path(dest).exists() and dest not in originals:raise SystemExit(f'Unplanned overwrite: {dest}')
    for src,dst in moves.items():print(f'MOVE {src} -> {dst}')
    for dest in sorted(set(changes)-set(moves.values())):print(f'UPDATE/CREATE {dest}')
    print(f'{len(moves)} moves; {len(changes)} destination writes.')
    if not a.apply: print('Plan only. No files changed. Add --apply to proceed.');return
    # Source-only transaction; restore original bytes if a filesystem write fails.
    written=[];removed=[]
    try:
        for dest,data in changes.items():
            f=Path(dest);f.parent.mkdir(parents=True,exist_ok=True);written.append(dest);f.write_bytes(data)
        for src in moves:
            if src not in changes:Path(src).unlink();removed.append(src)
    except BaseException:
        for dest in reversed(written):
            if dest in originals:Path(dest).write_bytes(originals[dest])
            elif Path(dest).exists():Path(dest).unlink()
        for src in removed:Path(src).write_bytes(originals[src])
        raise
    print('Migration applied locally. Review git status and run tests. Nothing committed or launched.')

if __name__=='__main__':main()
