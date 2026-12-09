"""Register frozen policies and evaluate a persistent equal-speed internal ladder."""
import argparse
import itertools
import json
from pathlib import Path
from tetris_ai import rating

def load_policy(entry, device):
    import torch
    from tetris_ai.model import load_multiplayer_weights
    if entry["kind"]=="cnn":
        if rating.digest(entry["path"]) != entry["id"]:
            raise ValueError("Model hash mismatch: "+entry["name"])
        return load_multiplayer_weights(entry["path"],device).eval().requires_grad_(False)
    # Frozen v1 heuristic: coefficients and first-max tie behavior match historical policy.
    class Heuristic(torch.nn.Module):
        observation_version=4
        recovery_weight=0.
        def __init__(self,style):
            super().__init__()
            self.register_parameter("dummy",torch.nn.Parameter(torch.zeros(1),requires_grad=False))
            self.weights={"balanced":(1.,1.,.15,.08),"aggressive":(2.5,.7,.1,.05),
                          "defensive":(.5,1.5,.2,.12)}[style]
        def batch_predict(self,states,device):
            a,h,b,t=self.weights
            return [a*s[1][7]-h*s[1][9]-b*s[1][10]-t*s[1][11]+.2*s[1][8] for s in states]
    return Heuristic(entry["name"].split("_")[1]).to(device).eval()

def play(a,b,profile,seed):
    import torch
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai.learning import board_health
    env=BattleMatch(profile,"balanced",seed,rating.CAP,player_pps=1.,
                    recovery_weight=a.recovery_weight,observation_version=a.observation_version)
    env.set_opponent_model(b)
    peaks=[0,0]
    with torch.inference_mode():
        while env.outcome is None:
            entries=list(env.get_next_states().items())
            values=a.batch_predict([v[0] for _,v in entries],next(a.parameters()).device)
            action,(_,seq)=entries[max(range(len(values)),key=values.__getitem__)]
            env.step(action,seq,mode="realistic",opponent_model=b)
            for i,board in enumerate((env.player,env.enemy)):
                peaks[i]=max(peaks[i],board_health(board.board[board.hidden_rows:])["holes"])
    details={}
    for seat,board,peak in zip(("first","second"),(env.player,env.enemy),peaks):
        assert board.generated==board.sent+board.cancelled
        details[seat]=dict(pieces=board.game_step-1,generated=board.generated,sent=board.sent,
                           cancelled=board.cancelled,lines=board.lines_cleared,peak_holes=peak)
    return env.outcome,details

def evaluate(db,args):
    import torch
    from tetris_ai import native_search
    if args.seeds<1: raise ValueError("Positive seed count required")
    torch.set_num_threads(args.threads)
    native_search.set_backend(args.search_backend)
    candidate=rating.resolve(db,args.model)
    opponents=[rating.resolve(db,n) for n in args.against]
    if not candidate["active"] or any(not o["active"] for o in opponents):
        raise ValueError("Retired competitors cannot play new games")
    if candidate["id"] in {o["id"] for o in opponents} or len({o["id"] for o in opponents})!=len(opponents):
        raise ValueError("Self matches or duplicate opponents")
    a=load_policy(candidate,args.device)
    for opponent in opponents:
        b=load_policy(opponent,args.device)
        for profile,seed,swap in itertools.product(rating.PROFILES,range(args.seed,args.seed+args.seeds),(False,True)):
            first,second=(opponent,candidate) if swap else (candidate,opponent)
            ids=(first["id"],second["id"])
            if db.execute("SELECT 1 FROM games WHERE first=? AND second=? AND profile=? AND seed=?",(*ids,profile,seed)).fetchone():
                continue
            outcome,details=play(b if swap else a,a if swap else b,profile,seed)
            rating.record(db,*ids,profile,seed,outcome,details)
            print(first["name"],second["name"],profile,seed,outcome,flush=True)
        del b
    print("Evaluation complete; run leaderboard to refit ratings.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,default=Path("ratings/ladder.sqlite3"))
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("register");r.add_argument("--model",type=Path,required=True);r.add_argument("--name")
    r=sub.add_parser("retire");r.add_argument("name")
    r=sub.add_parser("leaderboard");r.add_argument("--json",action="store_true");r.add_argument("--active-only",action="store_true")
    r=sub.add_parser("evaluate");r.add_argument("--model",required=True);r.add_argument("--against",nargs="+",required=True)
    r.add_argument("--seed",type=int,required=True);r.add_argument("--seeds",type=int,default=5)
    r.add_argument("--device",choices=("cpu","cuda"),default="cuda");r.add_argument("--threads",type=int,default=4)
    r.add_argument("--search-backend",choices=("auto","native","python"),default="native")
    args=p.parse_args()
    with rating.connect(args.db) as db:
        if args.command=="register": print(rating.register(db,args.model,args.name))
        elif args.command=="retire": rating.retire(db,args.name)
        elif args.command=="evaluate": evaluate(db,args)
        else:
            rows=[r for r in rating.fit(db) if not args.active_only or r["active"]]
            if args.json: print(json.dumps(rows,indent=2))
            else:
                print(f"{'Model':40} {'Elo':>8} {'SE':>7} {'W':>5} {'L':>5} {'Cap':>5} {'Draw':>5}")
                for r in rows:
                    elo="unrated" if r["elo"] is None else f'{r["elo"]:.0f}'
                    se="-" if r["rating_se"] is None else f'{r["rating_se"]:.0f}'
                    name=r["name"]+("" if r["active"] else " (retired)")
                    print(f'{name:40} {elo:>8} {se:>7} {r["wins"]:5} {r["losses"]:5} {r["caps"]:5} {r["draws"]:5}')
if __name__=="__main__": main()
