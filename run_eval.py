"""Evaluate multiplayer CNNs across explicit training rules and opponents."""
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
             device="cpu", threads=4):
    if threads <= 0:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    model=load_multiplayer_weights(path, device)
    results=evaluate_model(model, episodes, seed, max_pieces, render, profile, opponent, player_pps)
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
    args=p.parse_args()
    if args.search_backend is not None:
        native_search.set_backend(args.search_backend)
    comparison=[]
    for path in args.model:
        print(f"Evaluating {path}",flush=True)
        results=evaluate(path,args.episodes,args.seed,args.max_pieces,args.render,
                         args.profile,args.opponent,args.player_pps,
                         device=args.device,threads=args.threads)
        summary=summarize(results)
        comparison.append(dict(model=str(path),summary=summary,games=results))
        print(f"Overall: {summary}",flush=True)
    if args.output:
        destination=Path(args.output)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps(comparison[0]["games"] if len(comparison)==1
                                          else comparison,indent=2))
