"""Register frozen policies and evaluate a persistent equal-speed internal ladder."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import itertools
import json
from pathlib import Path
from contextlib import closing
from tetris_ai import rating


def load_policy(entry, device):
    import torch
    from tetris_ai.model import load_multiplayer_weights
    if entry['kind']=='cnn':
        if rating.digest(entry['path']) != entry['id']:
            raise ValueError('Model hash mismatch: '+entry['name'])
        return load_multiplayer_weights(entry['path'],device).eval().requires_grad_(False)
    class Heuristic(torch.nn.Module):
        observation_version=4
        recovery_weight=0.
        def __init__(self,style):
            super().__init__()
            self.register_parameter('dummy',torch.nn.Parameter(torch.zeros(1),requires_grad=False))
            self.weights={'balanced':(1.,1.,.15,.08),'aggressive':(2.5,.7,.1,.05),
                          'defensive':(.5,1.5,.2,.12)}[style]
        def batch_predict(self,states,device):
            a,h,b,t=self.weights
            return [a*s[1][7]-h*s[1][9]-b*s[1][10]-t*s[1][11]+.2*s[1][8] for s in states]
    return Heuristic(entry['name'].split('_')[1]).to(device).eval()


class Counted:
    def __init__(self,model):
        self.model=model
        self.moves=0
        self.observation_version=model.observation_version
        self.recovery_weight=model.recovery_weight
    def parameters(self):
        return self.model.parameters()
    def batch_predict(self,states,device):
        self.moves+=1
        return self.model.batch_predict(states,device)


def frozen_mcts_options():
    return dict(method='mcts', depth=7, root_width=4, scenarios=2, simulations=4, batch_size=256)


class PlannedSeat(Counted):
    """Match-local public bag history for a single planning policy."""
    def __init__(self, model, board, options):
        from tetris_ai.bag_search import PublicBagTracker
        super().__init__(model)
        self.board = board
        self.options = options
        self.tracker = PublicBagTracker(board.current_piece,board.queue)
        self.changes = self.expanded = self.rounds = 0
        self.elapsed_ms = 0.

    def planning_board(self):
        return self.board

    def pick(self, entries, device):
        from tetris_ai.bag_search import choose
        if self.moves:
            self.tracker.advance(self.board.queue,self.draws)
        i,info = choose(self.planning_board(),entries,self.model,self.tracker,device,
                        seed=123000+100*self.moves,**self.options)
        self.draws = 1+int(entries[i][0][2] and self.board.held_piece==-1)
        self.moves += 1
        self.changes += int(i!=info['baseline'])
        self.expanded += info['expanded']
        self.rounds += info['completed_rounds']
        self.elapsed_ms += info['elapsed_ms']
        return i

    def batch_predict(self, states, device):
        # BattleMatch supplies only encoded states for the second seat.
        import numpy as np
        entries = list(self.board.get_next_states().items())
        if len(entries)!=len(states) or any(
                not np.array_equal(x,y) for state,(_, (encoded,_)) in zip(states,entries)
                for x,y in zip(state,encoded)):
            raise RuntimeError('Second-seat candidate order changed during search')
        values = np.zeros(len(entries))
        values[self.pick(entries,device)] = 1.
        return values


def play(a,b,profile,seed,*,cap=rating.CAP,player_pps=1.,track_offense=False,
         planner=None,planner_second=False,heartbeat=None):
    import torch
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai.learning import board_health
    env=BattleMatch(profile,'balanced',seed,cap,player_pps=player_pps,
                    recovery_weight=a.recovery_weight,observation_version=a.observation_version)
    env.set_opponent_model(b)
    counted=Counted(b)
    if planner:
        planned = PlannedSeat(b,env.enemy,planner) if planner_second else PlannedSeat(a,env.player,planner)
        if planner_second:
            counted = planned
    if track_offense:
        from tetris_ai.offense import Tracker
        trackers = [Tracker(), Tracker()]
        for board in (env.player,env.enemy):
            board.garbage_origin = [False]*len(board.board)
    peaks=[0,0]
    with torch.inference_mode():
        while env.outcome is None:
            entries=list(env.get_next_states().items())
            if not entries: raise RuntimeError('No legal placements in nonterminal match')
            if planner and not planner_second:
                index=planned.pick(entries,next(a.parameters()).device)
            else:
                values=a.batch_predict([v[0] for _,v in entries],next(a.parameters()).device)
                index=max(range(len(values)),key=values.__getitem__)
            action,(_,seq)=entries[index]
            env.step(action,seq,mode='realistic',opponent_model=counted)
            if planner and heartbeat and (env.pieces==1 or env.pieces%25==0):
                heartbeat(planned.moves,planned.elapsed_ms,planned.changes)
            for i,board in enumerate((env.player,env.enemy)):
                if track_offense and trackers[i].moves < (env.pieces,counted.moves)[i]:
                    trackers[i].observe(board)
                peaks[i]=max(peaks[i],board_health(board.board[board.hidden_rows:])['holes'])
    details={}
    # game_step also counts the first empty-hold draw; count actual placements instead.
    for seat,board,peak,moves in zip(('first','second'),(env.player,env.enemy),peaks,(env.pieces,counted.moves)):
        assert board.generated==board.sent+board.cancelled
        details[seat]=dict(pieces=moves,generated=board.generated,sent=board.sent,
                           cancelled=board.cancelled,lines=board.lines_cleared,peak_holes=peak)
    if track_offense:
        for seat,tracker,board in zip(('first','second'),trackers,(env.player,env.enemy)):
            details[seat].update(tracker.finish(board,details[seat]['pieces']))
    if planner:
        row = details['second' if planner_second else 'first']
        if row['pieces']!=planned.moves:
            raise RuntimeError('Search count does not match placements')
        row.update(planning_calls=planned.moves,planning_changes=planned.changes,
                   planning_expanded=planned.expanded,planning_ms=planned.elapsed_ms,
                   completed_mcts_rounds=planned.rounds)
    return env.outcome,details


def missing_games(db, first, second, seed, seeds):
    for profile,game_seed,swap in itertools.product(rating.PROFILES,range(seed,seed+seeds),(False,True)):
        a,b=(second,first) if swap else (first,second)
        if not db.execute('SELECT 1 FROM games WHERE first=? AND second=? AND profile=? AND seed=?',
                          (a,b,profile,game_seed)).fetchone():
            yield a,b,profile,game_seed


def evaluate(db,args):
    import torch
    from tetris_ai import native_search
    if args.seeds<1: raise ValueError('Positive seed count required')
    torch.set_num_threads(args.threads)
    native_search.set_backend(args.search_backend)
    candidate=rating.resolve(db,args.model)
    opponents=[rating.resolve(db,n) for n in args.against]
    if not candidate['active'] or any(not o['active'] for o in opponents):
        raise ValueError('Retired competitors cannot play new games')
    if candidate['id'] in {o['id'] for o in opponents} or len({o['id'] for o in opponents})!=len(opponents):
        raise ValueError('Self matches or duplicate opponents')
    a=load_policy(candidate,args.device)
    for opponent in opponents:
        pending=list(missing_games(db,candidate['id'],opponent['id'],args.seed,args.seeds))
        if not pending: continue
        b=load_policy(opponent,args.device)
        for first,second,profile,seed in pending:
            swap=first==opponent['id']
            outcome,details=play(b if swap else a,a if swap else b,profile,seed)
            rating.record(db,first,second,profile,seed,outcome,details)
            print(rating.resolve(db,first)['name'],rating.resolve(db,second)['name'],profile,seed,outcome,flush=True)
        del b
    print('Evaluation complete; run leaderboard to refit ratings.')


def print_leaderboard(rows):
    print(f"{'Model':40} {'Elo':>8} {'SE':>7} {'W':>5} {'L':>5} {'Cap':>5} {'Draw':>5}")
    for r in rows:
        elo='unrated' if r['elo'] is None else f"{r['elo']:.0f}"
        se='-' if r['rating_se'] is None else f"{r['rating_se']:.0f}"
        name=r['name']+('' if r['active'] else ' (retired)')
        print(f"{name:40} {elo:>8} {se:>7} {r['wins']:5} {r['losses']:5} {r['caps']:5} {r['draws']:5}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('ratings/ladder.sqlite3'))
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('register');r.add_argument('--model',type=Path,required=True);r.add_argument('--name')
    r=sub.add_parser('retire');r.add_argument('name')
    r=sub.add_parser('merge',help='Merge manually confirmed identical models')
    r.add_argument('source');r.add_argument('target')
    r.add_argument('--dry-run',action='store_true');r.add_argument('--prefer-target',action='store_true')
    r=sub.add_parser('leaderboard');r.add_argument('--json',action='store_true');r.add_argument('--active-only',action='store_true')
    r=sub.add_parser('evaluate');r.add_argument('--model',required=True);r.add_argument('--against',nargs='+',required=True)
    r.add_argument('--seed',type=int,required=True);r.add_argument('--seeds',type=int,default=5)
    r.add_argument('--device',choices=('cpu','cuda'),default='cuda');r.add_argument('--threads',type=int,default=4)
    r.add_argument('--search-backend',choices=('auto','native','python'),default='native')
    args=p.parse_args()
    with closing(rating.connect(args.db)) as db:
        if args.command=='register': print(rating.register(db,args.model,args.name))
        elif args.command=='retire': rating.retire(db,args.name)
        elif args.command=='merge':
            if not args.dry_run:
                import sqlite3
                from datetime import datetime, timezone
                stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                backup=args.db.with_name(args.db.name+'.premerge-'+stamp+'.bak')
                with closing(sqlite3.connect(backup)) as copy:
                    db.backup(copy)
                print('Database backup:',backup,flush=True)
            report=rating.merge(db,args.source,args.target,dry_run=args.dry_run,
                                prefer_target=args.prefer_target)
            print(json.dumps(report,indent=2))
            if not args.dry_run:
                from evaluation.run_ladder_tournament import export
                print_leaderboard(export(db,args.db.resolve().parent))
        elif args.command=='evaluate': evaluate(db,args)
        else:
            rows=[r for r in rating.fit(db) if not args.active_only or r['active']]
            if args.json: print(json.dumps(rows,indent=2))
            else: print_leaderboard(rows)

if __name__=='__main__': main()
