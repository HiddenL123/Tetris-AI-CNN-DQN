"""Persistent policy-only replay for certified search discoveries.

Tactical solo outcomes and bootstrap preferences do not share the calibrated
multiplayer return target. Store their policy supervision separately.
"""
from pathlib import Path
import numpy as np
import torch
from curriculum.run_curriculum_v6 import atomic_torch
from .rating import digest

def validate(row):
    enc,p=row
    if len(enc)!=5 or len(p)==0 or len(enc[3])!=len(p) or len(enc[4])!=len(p):
        raise ValueError('Invalid policy replay dimensions')
    if any(not np.isfinite(x).all() for x in (*enc,p)) or np.any(p<0) or not np.isclose(p.sum(),1.):
        raise ValueError('Invalid policy replay target')
    return row

def write_policy(path,rows):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    payload=[]
    for enc,p in map(validate,rows):
        payload.append(([torch.as_tensor(np.array(x,copy=True)) for x in enc],
                        torch.as_tensor(np.array(p,copy=True))))
    if not payload:raise ValueError('Empty policy replay')
    atomic_torch(path,payload)
    return dict(path=str(path),sha256=digest(path),positions=len(payload))

def read_policy(item):
    path=Path(item['path'])
    if digest(path)!=item['sha256']:raise ValueError('Changed tactical replay')
    raw=torch.load(path,map_location='cpu',weights_only=True)
    if len(raw)!=item['positions']:raise ValueError('Tactical replay count changed')
    return [validate((tuple(x.numpy() for x in enc),p.numpy())) for enc,p in raw]

def load_policy_replay(items):
    return [row for item in items for row in read_policy(item)]
