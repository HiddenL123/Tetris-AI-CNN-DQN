"""Frozen seven-model round robin: matched queues, swapped seats, no training."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import itertools
import json
import os
from pathlib import Path

from rl.experiments.run_opponent_pilot import ROOT, write_json
from evaluation.run_final_validation import digest

RANKED=ROOT/'logs/dqn-ranked-pbt-20261205'
ONEHOT=ROOT/'logs/dqn-onehot-pbt-20261205'
MODELS=[
    ('new_slot2_5k', RANKED/'slot2/round_5000/model_final.pth'),
    ('new_slot4_10k', RANKED/'slot4/round_10000/model_final.pth'),
    ('previous_champion150k', ONEHOT/'champion130k_lr1e-05/round_150000/training/model_final.pth'),
    ('old_seed2_140k', ROOT/'logs/onehot-surgery-20261205/seed2_140k/model.pth'),
    ('seed2_160k', ONEHOT/'seed2_140k_lr1e-05/round_160000/training/model_final.pth'),
    ('old_seed1_140k', ROOT/'logs/onehot-surgery-20261205/seed1_140k/model.pth'),
    ('v4_final', ROOT/'logs/repertoire/v4_v5_baseline_20261201/v4_final.pth'),
]
PROFILES=('balanced','combo','pressure')


class Counted:
    def __init__(self, model):
        self.model=model;self.moves=0;self.observation_version=model.observation_version

    def parameters(self):return self.model.parameters()

    def batch_predict(self, states, device):
        self.moves+=1
        return self.model.batch_predict(states,device)


def play(first,second,models,profile,seed,cap):
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai.learning import board_health
    a,b=models[first],models[second]
    env=BattleMatch(profile,'balanced',seed,cap,player_pps=1.,
                    recovery_weight=a.recovery_weight,observation_version=a.observation_version)
    env.set_opponent_model(b)
    assert env.enemy_pps==env.player_pps==1.
    opponent=Counted(b);peaks={first:0,second:0}
    while env.outcome is None:
        entries=list(env.get_next_states().items())
        values=a.batch_predict([v[0] for _,v in entries],next(a.parameters()).device)
        action,(_,sequence)=entries[max(range(len(values)),key=values.__getitem__)]
        env.step(action,sequence,mode='realistic',opponent_model=opponent)
        for name,board in [(first,env.player),(second,env.enemy)]:
            peaks[name]=max(peaks[name],board_health(board.board[board.hidden_rows:])['holes'])
    assert opponent.moves in (env.pieces,env.pieces-1)
    for board in (env.player,env.enemy):assert board.generated==board.sent+board.cancelled
    return dict(first=first,second=second,profile=profile,seed=seed,outcome=env.outcome,
        winner=first if env.outcome=='win' else second if env.outcome=='loss' else None,
        pieces={first:env.pieces,second:opponent.moves},
        sent={first:env.player.sent,second:env.enemy.sent},
        cancelled={first:env.player.cancelled,second:env.enemy.cancelled},peak_holes=peaks)


def row(name,games):
    group=[g for g in games if name in (g['first'],g['second'])]
    w=sum(g['winner']==name for g in group)
    l=sum(g['winner'] is not None and g['winner']!=name for g in group)
    return dict(model=name,games=len(group),wins=w,losses=l,
        caps=sum(g['outcome']=='capped' for g in group),draws=sum(g['outcome']=='draw' for g in group),
        win_rate=w/(w+l) if w+l else None,
        attack_per_piece=sum(g['sent'][name] for g in group)/max(1,sum(g['pieces'][name] for g in group)),
        mean_peak_holes=sum(g['peak_holes'][name] for g in group)/len(group) if group else None)


def summarize(games,names):
    standings=sorted([row(n,games) for n in names],
                     key=lambda r:(-(r['win_rate'] if r['win_rate'] is not None else -1),-r['wins'],r['model']))
    return dict(standings=standings,
        head_to_head={a:{b:row(a,[g for g in games if {g['first'],g['second']}=={a,b}])
                        for b in names if b!=a} for a in names},
        profiles={p:[row(n,[g for g in games if g['profile']==p]) for n in names] for p in PROFILES})


def main(out,seed=101000,seeds=3,cap=500):
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    if seeds<1 or cap<1:raise ValueError('Positive seeds and cap required')
    manifest=[dict(name=n,path=str(p),sha256=digest(p)) for n,p in MODELS]
    out.mkdir(parents=True,exist_ok=False)
    total=len(MODELS)*(len(MODELS)-1)*len(PROFILES)*seeds
    write_json(out/'protocol.json',dict(models=manifest,seeds=list(range(seed,seed+seeds)),
        profiles=PROFILES,max_pieces=cap,total_games=total,swapped_seats=True,placement_speed=1.,
        rules='Generalized simulator profiles; realistic legal movement playback; no search, exploration or teacher.',
        scoring='Rank decided win rate wins/(wins+losses), then wins. Caps/draws separate; no points for caps.',
        caveat='Selected candidates, three shared seed clusters; tournament-specific results, not general human-level strength.'))
    status=dict(status='running',stage='loading',pid=os.getpid(),completed=0,total=total)
    write_json(out/'status.json',status);games=[]
    try:
        torch.set_num_threads(4);native_search.set_backend('native')
        models={e['name']:load_multiplayer_weights(e['path'],'cuda').requires_grad_(False) for e in manifest}
        with torch.inference_mode():
            for a,b in itertools.combinations(models,2):
                for profile in PROFILES:
                    for game_seed in range(seed,seed+seeds):
                        for first,second in ((a,b),(b,a)):
                            status.update(stage='playing',match=dict(first=first,second=second,profile=profile,seed=game_seed))
                            write_json(out/'status.json',status)
                            games.append(play(first,second,models,profile,game_seed,cap))
                            write_json(out/'results.json',dict(complete=len(games)==total,games=games,**summarize(games,list(models))))
                            status['completed']=len(games);write_json(out/'status.json',status)
                            print(f'{len(games)}/{total} {first} vs {second} {profile} seed={game_seed}: {games[-1]["winner"] or games[-1]["outcome"]}',flush=True)
        if any(digest(e['path'])!=e['sha256'] for e in manifest):raise RuntimeError('A source changed during evaluation')
        status.update(status='complete',stage='complete')
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=101000);p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--max-pieces',type=int,default=500)
    args=p.parse_args();main(args.output.resolve(),args.seed,args.seeds,args.max_pieces)
