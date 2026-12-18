"""Opt-in source migration for the committed solo adapter; run from repo root.
No gameplay is started. Existing solo safety checks remain in place.
"""
from pathlib import Path
import argparse


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one source match: {old[:100]!r}')
    return text.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--apply', action='store_true'); args = p.parse_args()
    paths = [Path('external_clients/visual_client.py'), Path('external_clients/jstris_visual.py')]
    a,b = [x.read_text(encoding='utf-8') for x in paths]
    a = replace(a, "def choose(env,model,device='cpu',allow_hold=True):", "def choose(env,model,device='cpu',allow_hold=True,allow_softdrop=False):")
    a = replace(a, "if 's' not in v[1]]", "if allow_softdrop or 's' not in v[1]]")
    a = replace(a, "No supported placement; soft-drop tucks are disabled in this prototype", "No supported placement under the selected movement constraints")
    b = replace(b, "'UP':0x26,'SPACE'", "'UP':0x26,'DOWN':0x28,'SPACE'")
    b = replace(b, "for key in ('a','d','q','e','c',' '):", "config['keys'].setdefault('s','DOWN')\n        for key in ('a','d','q','e','c',' ','s'):")
    b = replace(b, "(0x25,0x26,0x27)", "(0x25,0x26,0x27,0x28)")
    b = replace(b, "'c':'C',' ':'SPACE'", "'c':'C','s':'DOWN',' ':'SPACE'")
    b = replace(b, "choose(working,model,allow_hold=False)", "choose(working,model,allow_hold=False,allow_softdrop=config.get('solo_softdrop',False))")
    b = replace(b, "choose(env,model,allow_hold=False)", "choose(env,model,allow_hold=False,allow_softdrop=config.get('solo_softdrop',False))")
    b = replace(b, "choose(env,model)", "choose(env,model,allow_softdrop=config.get('solo_softdrop',False))")
    b = replace(b, "'d':([1,0],0),'q':", "'d':([1,0],0),'s':([0,1],0),'q':")
    for path, content in zip(paths,(a,b)):
        compile(content,str(path),'exec')
    if not args.apply:
        print('Source anchors and Python syntax verified. No files modified. Use --apply to update the two files.'); return
    for path in paths:
        backup = path.with_suffix(path.suffix+'.pre-softdrop')
        if backup.exists(): raise FileExistsError(backup)
    for path, content in zip(paths,(a,b)):
        backup = path.with_suffix(path.suffix+'.pre-softdrop')
        backup.write_bytes(path.read_bytes()); path.write_text(content,encoding='utf-8')
    print('Patched solo adapter. Set solo_softdrop=true in calibration JSON only for permitted solo tests. Bind soft drop to Down; test at low gravity. No playback started.')

if __name__ == '__main__': main()
