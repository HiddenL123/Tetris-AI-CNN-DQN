"""Keep V2 native PUCT base backups consistent with optional DQN targets.

For a complete real episode, potential shaping telescopes:
    z_shaped = z_base - phi(s)
    v_base = v_shaped + phi(s)
with phi(terminal)=0 and the same gamma. Caps are terminal by existing
simulator convention. Imagined native edges retain their base rewards.
"""
import numpy as np

MODES=('base','dqn-shaped')

def potential(boards,recovery_weight):
    dense=np.asarray(boards,dtype=bool)
    if dense.ndim!=3 or dense.shape[1:]!=(22,10):raise ValueError('Expected batch of 22x10 boards')
    vis=dense[:,2:,:]
    heights=np.where(vis.any(axis=1),20-vis.argmax(axis=1),0)
    holes=np.maximum.accumulate(vis,axis=1)&~vis
    covering=np.cumsum(vis,axis=1)
    cost=.04*holes.sum(axis=(1,2))+.005*(covering*holes).sum(axis=(1,2))+.015*np.maximum(0,heights.max(axis=1)-12)**2
    return -float(recovery_weight)*np.minimum(4.,cost)

def base_values(values,boards,recovery_weight,mode):
    if mode not in MODES:raise ValueError('Unknown V2 value target mode')
    v=np.asarray(values,dtype=np.float64)
    return v+potential(boards,recovery_weight) if mode=='dqn-shaped' else v

def shaped_target(base_return,board,recovery_weight,mode):
    if mode not in MODES:raise ValueError('Unknown V2 value target mode')
    return float(base_return-potential(np.asarray(board)[None],recovery_weight)[0]) if mode=='dqn-shaped' else float(base_return)
