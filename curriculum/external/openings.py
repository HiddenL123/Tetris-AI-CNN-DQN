"""Backwards, exact-cover TSD openers and matched overhang variants."""
import itertools
from collections import defaultdict
from functools import lru_cache

from curriculum.external.run_external_curriculum import PIECES, make_root
from tetris_ai.tetris import TETROMINOS


@lru_cache(maxsize=1)
def opening_layouts():
    """Tile an empty-field first-bag TSD with five different non-T pieces."""
    options = defaultdict(list)
    for piece,rots in TETROMINOS.items():
        if piece==1:
            continue
        done = set()
        for rot,offsets in rots.items():
            for x in range(-2,10):
                for y in range(15,22):
                    cells = frozenset((x+i,y+j) for i,j in offsets)
                    if cells in done or not all(0<=i<10 and 18<=j<22 for i,j in cells):
                        continue
                    done.add(cells)
                    for cell in cells:
                        options[cell].append((piece,cells,((x,y),rot,False,'other')))

    def tile(left,used=0):
        if not left:
            yield ()
            return
        for piece,cells,key in options[min(left)]:
            if used & (1<<piece) or not cells<=left:
                continue
            for tail in tile(left-cells,used | (1<<piece)):
                yield ((piece,cells,key),)+tail

    def drop_order(layout,occupied=frozenset()):
        if not layout:
            yield ()
            return
        for entry in layout:
            piece,cells,key = entry
            if any((x,h) in occupied for x,y in cells for h in range(18,y)):
                continue
            if not any(y==21 or (x,y+1) in occupied for x,y in cells):
                continue
            for tail in drop_order(tuple(t for t in layout if t!=entry),occupied|cells):
                yield ((PIECES[piece],key),)+tail

    result = {}
    for x in range(1,9):
        lower = {(i,j) for i in range(10) for j in (20,21)
                 if i!=x and not (j==20 and abs(i-x)==1)}
        for n in (3,4):
            for cols in itertools.combinations([i for i in range(10) if i!=x],n):
                if (x-1 in cols)==(x+1 in cols):
                    continue
                for top in itertools.combinations(cols,4-n):
                    field = lower | {(i,19) for i in cols} | {(i,18) for i in top}
                    for layout in tile(field):
                        for seq in drop_order(layout):
                            stream = ''.join(p for p,k in seq)+'T'
                            path = [k for p,k in seq]+[((x-1,19),180,False,'rotate')]
                            result.setdefault(stream,[]).append(path)
    return result


def opening_queues():
    """First-bag candidates including a T held until the finishing lock."""
    queues = {}
    for stream,paths in opening_layouts().items():
        spare, = set(PIECES)-set(stream)
        queues[stream+spare] = paths
        for j in range(5):
            queue = stream[:j]+'T'+stream[j:-1]+spare
            queues[queue] = [[(pos,rot,i in (j,len(path)-1),last)
                              for i,(pos,rot,_,last) in enumerate(path)] for path in paths]
    return queues


def queue_split(seed):
    import random
    queues = opening_queues()
    groups = defaultdict(list)
    for queue in queues:
        order = queue.replace('T','')
        groups[min(order,mirror(order))].append(queue)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    test = set(keys[::5])
    train = [q for k in keys if k not in test for q in groups[k]]
    random.Random(seed+1).shuffle(train)
    return queues,train,[q for k in keys if k in test for q in groups[k]]


def mirror(stream):
    return stream.translate(str.maketrans('LJSZ','JLZS'))


def reflected(env,path,stream,teacher,seed):
    b = env.player
    stream = mirror(stream)
    root = make_root(dict(board=[r[::-1] for r in b.board[b.hidden_rows:]],stream=stream),teacher,seed)
    new = []
    for piece,((x,y),rot,held,last) in zip(stream,path):
        if held:
            raise ValueError('Reflection requires a no-hold source')
        cells = {(9-x-i,y+j) for i,j in TETROMINOS[PIECES.index(mirror(piece))][rot]}
        rotation = (-rot)%360
        offsets = TETROMINOS[PIECES.index(piece)][rotation]
        xx = min(i for i,j in cells)-min(i for i,j in offsets)
        yy = min(j for i,j in cells)-min(j for i,j in offsets)
        if {(xx+i,yy+j) for i,j in offsets}!=cells:
            raise ValueError('Invalid reflection')
        new.append(((xx,yy),rotation,False,last))
    return root,new,stream


def overhang(teacher,rng,seed,shape):
    x = rng.randint(3,7)
    board = [[int(i!=x and not (i==x+1 and y==1)) for i in range(10)]
             for y in range(3)]
    width = {'L':1,'S':0,'I':3}[shape]
    support = [int(x-width<=i<x) for i in range(10)]
    # Irregular shoulders outside the kick corridor and placement footprint.
    for i in range(10):
        if (i<x-3 or i>x+2) and rng.random()<.45:
            support[i]=1
    pos,rot = {'L':((x-2,16),180),'S':((x-2,17),0),'I':((x-3,16),0)}[shape]
    path = [(pos,rot,False,'rotate'),((x-1,19),90,False,'rotate')]
    stream = shape+'T'
    choices = [i for i in range(9) if (i+1<x or i>x+1) and not any(support[i:i+2])]
    if choices and rng.random()<.5:
        left = rng.choice(choices)
        for row in board[:2]:
            row[left:left+2] = [0,0]
        path.insert(0,((left-1,19),0,False,'other'))
        stream = 'O'+stream
    board.insert(0,support)
    return make_root(dict(board=board,stream=stream),teacher,seed),path,stream
