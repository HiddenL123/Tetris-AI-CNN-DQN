"""Fit the TBP-only database with a stable explicit 1000 Elo anchor."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from tetris_ai import rating

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path,help='Benchmark output folder containing competitors.json')
    p.add_argument('--anchor',help='Competitor ID or name; default is the local model of --run')
    a=p.parse_args()
    meta=json.loads((a.run/'competitors.json').read_text())
    with closing(rating.connect(meta['ladder'],protocol=meta['protocol'])) as db:
        anchor=rating.resolve(db,a.anchor or meta['local'])['id']
        rows=[r for r in rating.fit(db,anchor=anchor) if r['kind'] in ('native','tbp')]
    report=dict(anchor=anchor,protocol=meta['protocol'],ratings=rows)
    (a.run/'leaderboard.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
