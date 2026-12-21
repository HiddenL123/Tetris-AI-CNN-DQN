"""Bounded planning presets. Depth is a maximum, never a promise."""
import math
import numpy as np


def settings(board,max_depth=7,root_width=4,scenarios=2,simulations=4,budget_ms=None,adaptive=True):
    if not 1<=max_depth<=7 or min(root_width,scenarios,simulations)<1:raise ValueError('Invalid search settings')
    if budget_ms is not None and (not math.isfinite(budget_ms) or budget_ms<=0):raise ValueError('Invalid budget')
    if not adaptive:
        return dict(depth=max_depth,root_width=root_width,scenarios=scenarios,simulations=simulations,time_limit_ms=budget_ms)
    height=max((len(board.board)-i for i,row in enumerate(board.board) if any(row)),default=0)
    pending=sum(p.lines for p in board.pending)
    # Danger and time are separate: recovery merits deeper analysis if time permits.
    depth=7 if height<=4 else (4 if height>=13 or pending>=4 else 3)
    roots=root_width
    if budget_ms is not None:
        depth=min(depth,1 if budget_ms<=200 else 2 if budget_ms<=600 else 3 if budget_ms<=1500 else 7)
        if budget_ms<=600:
            roots=min(roots,2);scenarios=1;simulations=1
        elif budget_ms<=1500:
            roots=min(roots,3);scenarios=1;simulations=min(2,simulations)
    return dict(depth=min(max_depth,depth),root_width=roots,scenarios=scenarios,simulations=simulations,time_limit_ms=budget_ms)
