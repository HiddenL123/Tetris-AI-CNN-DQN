"""Matched CPU-only BFS versus bit-parallel legal placement microbenchmark."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from tetris_ai import native_search
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.tetris import TETROMINOS


def keys(placements):
    return {(p,r,last) for p,r,last,_ in placements}


def fixtures(seed,count):
    rng=random.Random(seed)
    b=VersusBoard(seed=seed)
    # Reachable boards from varied placements; reset on topout.
    for i in range(count):
        if b.game_over:b=VersusBoard(seed=rng.randrange(2**32))
        yield b
        actions=b.get_next_states()
        if not actions:
            b=VersusBoard(seed=rng.randrange(2**32));continue
        key=rng.choice(list(actions))
        b.play_moves(key,mode='realistic',move_seq=actions[key][1])
        b.clock+=1/b.placement_rate
        if i%4==2:b.enqueue(3)
        b.resolve_garbage(rng)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--positions',type=int,default=100)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--seed',type=int,default=76820)
    p.add_argument('--output',type=Path,default=Path('logs/movegen-bitparallel.json'))
    a=p.parse_args()
    if min(a.positions,a.repeats)<1 or a.output.exists():p.error('Invalid counts or output exists')
    native_search.set_backend('native')
    # Measure kernel/wrapper rather than warmed cache hits.
    native_search.set_engine('reference')
    native_search.set_exact_kernels(False)
    native_search.set_movegen('bfs')
    rows=[]
    for i,b in enumerate(fixtures(a.seed,a.positions)):
        if not b.is_valid_position(TETROMINOS[b.current_piece][b.current_rotation],b.current_pos):
            continue
        times={};results={}
        for mode in (('bfs','bitparallel') if i%2==0 else ('bitparallel','bfs')):
            native_search.set_movegen(mode)
            # Warm the mode outside timing.
            results[mode]=native_search.enumerate_placements(b)
            elapsed=[]
            for _ in range(a.repeats):
                start=time.perf_counter()
                native_search.enumerate_placements(b)
                elapsed.append((time.perf_counter()-start)*1e6)
            times[mode]=elapsed
        old,new=keys(results['bfs']),keys(results['bitparallel'])
        row=dict(position=i,piece=b.current_piece,bfs=len(old),bitparallel=len(new),
                 missing=sorted(old-new),additional=sorted(new-old),microseconds=times)
        rows.append(row)
        native_search.set_movegen('bfs')
        if row['missing']:break
    if not rows:raise RuntimeError('No benchmark positions')
    def summary(mode):
        times=sorted(t for row in rows for t in row['microseconds'][mode])
        return dict(mean_us=statistics.mean(times),median_us=statistics.median(times),
                    p95_us=times[min(len(times)-1,int(.95*len(times)))])
    old,new=summary('bfs'),summary('bitparallel')
    result=dict(positions=len(rows),seed=a.seed,repeats=a.repeats,
                bfs=old,bitparallel=new,speedup=old['mean_us']/new['mean_us'],
                missing=sum(len(r['missing']) for r in rows),additional=sum(len(r['additional']) for r in rows),
                rows=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='rows'},flush=True)
    if result['missing']:raise AssertionError('Legacy legal placements lost; inspect output')


if __name__=='__main__':main()
