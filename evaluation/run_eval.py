"""Evaluate multiplayer CNNs across explicit training rules and opponents."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path
import torch
from tetris_ai.multiplayer import OPPONENTS
from tetris_ai.evaluation import evaluate_model, summarize
from tetris_ai.rules import PROFILES
from tetris_ai.model import load_multiplayer_weights
from tetris_ai import native_search


def evaluate(path, episodes=20, seed=1000, max_pieces=1000, render=False,
             profile="all", opponent="all", player_pps=1., output=None,
             device="cpu", threads=4, planner=None, opponent_blind=False):
    if threads <= 0:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    model=load_multiplayer_weights(path, device)
    results=evaluate_model(model, episodes, seed, max_pieces, render, profile, opponent, player_pps,
                           planner=planner,opponent_blind=opponent_blind)
    if output:
        destination=Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(results,indent=2))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="+", help="Explicit weight files; no full replay checkpoints")
    p.add_argument("--episodes",type=int,default=20,help="Games per rules/opponent combination")
    p.add_argument("--seed",type=int,default=1000)
    p.add_argument("--max-pieces",type=int,default=1000)
    p.add_argument("--render",action="store_true")
    p.add_argument("--profile",choices=["all",*PROFILES],default="all")
    p.add_argument("--opponent",choices=["all",*OPPONENTS],default="all")
    p.add_argument("--player-pps",type=float,default=1.)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--search-backend", choices=["auto", "python", "native"], default=None,
                   help="Placement search; defaults to TETRIS_SEARCH_BACKEND or auto")
    p.add_argument("--output",help="Optional JSON results path")
    p.add_argument('--planner',choices=['greedy','bag'],default='greedy',
                   help='Bag search replans after every placement; always masks opponent summaries')
    p.add_argument('--planner-depth',type=int,choices=range(1,15),default=7)
    p.add_argument('--planner-width',type=int,default=2)
    p.add_argument('--planner-root-width',type=int,default=3)
    p.add_argument('--planner-scenarios',type=int,default=2)
    p.add_argument('--opponent-blind',action='store_true',help='Explicit legacy-input mask, also usable with greedy policy')
    args=p.parse_args()
    if min(args.planner_width,args.planner_root_width,args.planner_scenarios)<=0:
        p.error('Planner widths/scenarios must be positive')
    planner=(dict(depth=args.planner_depth,width=args.planner_width,
                  root_width=args.planner_root_width,scenarios=args.planner_scenarios)
             if args.planner=='bag' else None)
    if planner is not None or args.opponent_blind:
        print('Evaluation adapter masks opponent summaries; legacy weights were not trained with this mask.',flush=True)
    if args.search_backend is not None:
        native_search.set_backend(args.search_backend)
    comparison=[]
    for path in args.model:
        print(f"Evaluating {path}",flush=True)
        results=evaluate(path,args.episodes,args.seed,args.max_pieces,args.render,
                         args.profile,args.opponent,args.player_pps,
                         device=args.device,threads=args.threads,planner=planner,opponent_blind=args.opponent_blind)
        summary=summarize(results)
        comparison.append(dict(model=str(path),summary=summary,games=results))
        print(f"Overall: {summary}",flush=True)
    if args.output:
        destination=Path(args.output)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps(comparison[0]["games"] if len(comparison)==1
                                          else comparison,indent=2))
