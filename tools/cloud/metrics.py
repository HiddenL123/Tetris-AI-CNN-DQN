"""Recover TensorBoard scalars from completed JSON logs; optionally follow new logs."""
import argparse
import json
import math
from pathlib import Path
import re
import time

from .common import atomic_json, sha256


def scalars(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from scalars(child, (prefix+'/'+key).strip('/'))
    elif isinstance(value, (int,float)) and not isinstance(value,bool) and math.isfinite(value):
        yield prefix, value


def records(root):
    for path in sorted(Path(root).rglob('*.json')):
        if path.name not in {'training.json','progress.json','selection.json','round.json','confirmation.json'}:
            continue
        try:
            value=json.loads(path.read_text())
        except (OSError,ValueError):
            continue
        name=path.relative_to(root).as_posix()
        match=re.search(r'round_(\d+)_attempt(\d+)/slot(\d+)',name)
        if match:
            round_no,attempt,slot=map(int,match.groups())
            prefix=f'slot{slot}/attempt{attempt}/{path.stem}'
            if path.name in ('training.json','progress.json'):
                payload={k:v for k,v in value.items() if k in ('updates','fallback_draws','teacher_summary','tactical_positions')}
            else:
                payload=value.get('summary',{})
            for tag, number in scalars(payload):
                step=(round_no-1)*100+value['iteration'] if path.name=='progress.json' else round_no
                yield path, prefix+'/'+tag, number, step
            if path.name in ('training.json','progress.json'):
                for report in value.get('optimizer_metrics',[]):
                    for tag,number in scalars(report):
                        if tag!='iteration':
                            yield path,f'slot{slot}/attempt{attempt}/{path.stem}/optimizer/{tag}',number,(round_no-1)*100+report['iteration']
        elif path.name=='round.json':
            round_no=int(path.parent.name.split('_')[1])
            for i,item in enumerate(value['members'],1):
                yield path,f'population/slot{i}/learning_rate',item['rate'],round_no
                yield path,f'population/slot{i}/lineage_updates',item['lineage_updates'],round_no


def update(root, output, writer):
    cursor=output/'imported.json'
    known=json.loads(cursor.read_text()) if cursor.exists() else {}
    changed={}
    for path,tag,number,step in records(root):
        key=path.relative_to(root).as_posix()
        if key not in changed:
            changed[key]=sha256(path)
        if known.get(key)!=changed[key]:
            writer.add_scalar(tag,number,step)
    writer.flush()
    atomic_json(cursor,known|changed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    a.output.mkdir(parents=True,exist_ok=True)
    with SummaryWriter(str(a.output)) as writer:
        while True:
            update(a.experiment,a.output,writer)
            if not a.watch:break
            time.sleep(30)


if __name__=='__main__':
    main()
