"""Reactive, opponent-blind bag planning; no new opponent actions inside rollouts."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from pathlib import Path
import torch
from tetris_ai.bag_search import PublicBagTracker,choose
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rules import PROFILES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--depth',type=int,default=7);p.add_argument('--width',type=int,default=2)
    p.add_argument('--root-width',type=int,default=3);p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--max-pieces',type=int,default=50);p.add_argument('--seed',type=int,default=82000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--profile',choices=PROFILES,default='balanced')
    args=p.parse_args()
    if args.output.exists():p.error('Output exists')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    model=load_multiplayer_weights(args.model,args.device)
    print('Legacy opponent summaries are masked; no new opponent actions in simulations. Replanning every placement.',flush=True)
    match=BattleMatch(args.profile,'balanced',args.seed,args.max_pieces,
                      recovery_weight=model.recovery_weight,observation_version=model.observation_version)
    tracker=PublicBagTracker(match.player.current_piece,match.player.queue)
    trace=[];started=time.perf_counter()
    with torch.inference_mode():
        while match.outcome is None:
            entries=list(match.get_next_states().items())
            index,info=choose(match.player,entries,model,tracker,args.device,args.depth,args.width,
                              args.root_width,args.scenarios,seed=123000+match.pieces*100)
            action,(_,sequence)=entries[index]
            draws=1+int(action[2] and match.player.held_piece==-1)
            match.step(action,sequence,mode='realistic')
            if match.outcome is None:tracker.advance(match.player.queue,draws)
            trace.append(dict(piece=match.pieces,changed=index!=info['baseline'],**info))
            args.output.write_text(json.dumps(dict(complete=match.outcome is not None,
                metrics=match.metrics(),seconds=time.perf_counter()-started,trace=trace),indent=2))
            print(match.pieces,info,flush=True)


if __name__=='__main__':main()
