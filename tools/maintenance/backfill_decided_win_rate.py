"""Derive consistent TensorBoard win/(win+loss) series from saved validation counts.

Historical event files and JSON reports are never rewritten. Watch mode captures
remaining validation records from a running supervisor, then exits when it ends.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
from pathlib import Path
import time
from torch.utils.tensorboard import SummaryWriter


def main(root,output,watch):
    root=root.resolve();output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    writers={};seen=set()
    try:
        while True:
            for path in root.glob('**/validation/step*.json'):
                if path.is_relative_to(output) or path in seen:continue
                try:data=json.loads(path.read_text())
                except (OSError,json.JSONDecodeError):continue
                s=data['summary'];decided=s['wins']+s['losses']
                relative=path.parent.parent.relative_to(root)
                writer=writers.setdefault(relative,None)
                if writer is None:
                    writer=writers[relative]=SummaryWriter(str(output/relative))
                if decided:
                    writer.add_scalar('validation/win_rate_decided',s['wins']/decided,data['step'])
                writer.add_scalar('validation/decided_games',decided,data['step'])
                writer.add_scalar('validation/capped',s['capped'],data['step'])
                writer.flush();seen.add(path)
            state=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
            finished=not watch or state.get('status') in ['complete','failed']
            (output/'status.json').write_text(json.dumps(dict(status='complete' if finished else 'watching',
                validation_records=len(seen),source=str(root),definition='wins/(wins+losses); undefined with no decisions'),indent=2))
            if finished:break
            time.sleep(20)
    finally:
        for writer in writers.values():writer.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args();main(args.run,args.output,args.watch)
