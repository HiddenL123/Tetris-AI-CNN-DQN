"""Read-only capability diagnostics; no negative labels for uncertified actions."""
from collections import defaultdict
from contextlib import contextmanager
import numpy as np


@contextmanager
def preserve_rng():
    import random
    import torch
    python=random.getstate(); numpy=np.random.get_state(); cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try: yield
    finally:
        random.setstate(python);np.random.set_state(numpy);torch.set_rng_state(cpu)
        if cuda is not None: torch.cuda.set_rng_state_all(cuda)


def node_depths(paths, depth=0):
    groups={}
    for path in paths:
        if path: groups.setdefault(path[0],[]).append(path[1:])
    if not groups: return []
    result=[depth]
    for tails in groups.values():
        if any(tails): result.extend(node_depths(tails,depth+1))
    return result


def selection_key(record, priority='success'):
    v=record['validation']
    return tuple(v[k] for k in (('success','safe_success','known_first') if priority=='success'
                                else ('safe_success','success','known_first')))


def measure(bank, refs, model, device, control=False):
    from curriculum.legacy import run_curriculum_v5 as v
    from curriculum.legacy.run_curriculum_v4 import node_metrics
    rows=[]; by_depth=defaultdict(list); magnitudes=[]; lengths=[]
    for ref in refs:
        row=bank.get(ref); identifier=f'{ref[0]}:{ref[1]}'
        if control:
            q=np.asarray(model.batch_predict(row['states'],device))
            if not np.isfinite(q).all(): raise FloatingPointError('Nonfinite diagnostic Q values')
            magnitudes.extend([float(x) for x in q]); continue
        depths=node_depths(row['paths'])
        if len(depths)!=len(row['nodes']): raise ValueError('Certified path/node traversal differs')
        for depth,node in zip(depths,row['nodes']):
            q=np.asarray(model.batch_predict(node['states'],device))
            if not np.isfinite(q).all(): raise FloatingPointError('Nonfinite diagnostic Q values')
            _,gap=node_metrics(q,node['valid'])
            by_depth[depth].append((int(q.argmax() in node['valid']),gap))
        success,end,trace=v.greedy(row['env'],model,device,row['depth'],goal_lines=row.get('goal_lines',2))
        safe=bool(v.safe(end,row['reference'],row['env']))
        holes,height=v.health(end.player)
        rows.append(dict(id=identifier,success=bool(success),safe_success=bool(success and safe),
                         endpoint_safe=safe,placements=len(trace),certified_length=row['depth'],
                         holes=holes,height=height,survived=not end.player.game_over))
        lengths.append(row['depth'])
    result=dict(per_puzzle=rows)
    if control:
        result.update(q_abs_mean=float(np.mean(np.abs(magnitudes))) if magnitudes else None,
                      q_abs_max=max(map(abs,magnitudes),default=None))
    else:
        result.update(continuation_by_depth={str(d):dict(n=len(xs),known_action_count=sum(x[0] for x in xs),
            known_action_fraction=sum(x[0] for x in xs)/len(xs),
            certified_vs_unverified_q_gap=float(np.mean([x[1] for x in xs if x[1] is not None])) if any(x[1] is not None for x in xs) else None)
            for d,xs in by_depth.items()},mean_certified_length=float(np.mean(lengths)) if lengths else None)
    return result


def transitions(previous, current):
    old={r['id']:r['success'] for r in previous}; new={r['id']:r['success'] for r in current}
    common=old.keys() & new.keys()
    return dict(compared=len(common),gained=sorted(k for k in common if new[k] and not old[k]),
                lost=sorted(k for k in common if old[k] and not new[k]))
