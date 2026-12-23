"""Offline equal-PPS native vs TBP engine matches. No keyboard/screen pipeline."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from curriculum.distillation.run_dynamic_policy import engine
from curriculum.run_curriculum_v6 import atomic_json
from rl.run_az import summary
from tetris_ai import rating
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.dynamic_policy import legal_moves
from tetris_ai.learning import board_health
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rules import PROFILES
from tetris_ai.tbp import Client,Process
from tetris_ai.tbp_policy import LocalPolicy,policy_args

def game(a,local,client,seed,profile,seat):
    env=BattleMatch(profile,'balanced',seed,a.cap,player_pps=a.pps)
    env.enemy_pps=env.player_pps
    boards=(env.player,env.enemy)
    trackers=[PublicBagTracker(b.current_piece,b.queue) for b in boards]
    turns=[0,0];times=[[],[]];peaks=[0,0];tetris=[0,0];tsd=[0,0]
    client.stop()
    counts=(client.resets,client.rejected,client.forfeits,client.requests)
    def pick(i):
        b=boards[i];tick=time.perf_counter()
        if i==seat:result=local.pick(b,trackers[i],seed+turns[i]*31+i)
        else:result=client.pick(b,legal_moves(b))
        times[i].append(1000*(time.perf_counter()-tick))
        if result is None:return None
        action,seq=result
        return action,seq,1+int(action[2] and b.held_piece==-1)
    try:
        while not env.outcome:
            picked=[pick(0),None]
            if picked[0] is None:env.outcome='loss';break
            def provider(_):
                picked[1]=pick(1)
                return picked[1][:2] if picked[1] else None
            env.step(*picked[0][:2],mode='realistic',opponent_move_provider=provider)
            for i,b in enumerate(boards):
                if picked[i] is None:continue
                turns[i]+=1
                tetris[i]+=int(b.last_lines==4)
                tsd[i]+=int(b.last_spin=='T Full' and b.last_lines==2)
                peaks[i]=max(peaks[i],board_health(b.board[b.hidden_rows:])['holes'])
                if not env.outcome:trackers[i].advance(b.queue,picked[i][2])
    finally:client.stop()
    result=[]
    for i,b in enumerate(boards):
        outcome=env.outcome if i==0 else {'win':'loss','loss':'win'}.get(env.outcome,env.outcome)
        result.append(dict(seed=seed,profile=profile,seat=i,outcome=outcome,pieces=turns[i],
            generated=int(b.generated),sent=int(b.sent),cancelled=int(b.cancelled),received=int(b.received),
            tetris=tetris[i],tsd=tsd[i],peak_holes=peaks[i],decisions=len(times[i]),
            mean_elapsed_ms=float(np.mean(times[i])) if times[i] else 0.,
            p95_decision_ms=float(np.percentile(times[i],95)) if times[i] else 0.))
    external=result[1-seat]
    external.update(dict(zip(('resets','rejected_moves','forfeits','requests'),
        (x-y for x,y in zip((client.resets,client.rejected,client.forfeits,client.requests),counts)))))
    return dict(local=result[seat],external=external)

def identity(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);policy_args(p)
    p.add_argument('--output',required=True,type=Path)
    bot=p.add_mutually_exclusive_group(required=True)
    bot.add_argument('--bot-command',help='JSON argv array, shell disabled')
    bot.add_argument('--bot-exe',type=Path,help='Executable path for engines requiring no arguments')
    p.add_argument('--ladder',type=Path,help='Optional shared TBP-only match database')
    p.add_argument('--bot-cwd',type=Path)
    p.add_argument('--think-ms',type=float,default=100.)
    p.add_argument('--timeout',type=float,default=30.)
    p.add_argument('--cap',type=int,default=300)
    p.add_argument('--episodes',type=int,default=6)
    p.add_argument('--seed',type=int,default=17400000)
    p.add_argument('--pps',type=float,default=1.)
    p.add_argument('--profiles',nargs='+',choices=list(PROFILES),default=['balanced'])
    a=p.parse_args()
    argv=json.loads(a.bot_command) if a.bot_command else [str(a.bot_exe.resolve())]
    if not isinstance(argv,list) or not argv or not all(isinstance(x,str) for x in argv):p.error('Expected JSON argv list')
    if min(a.episodes,a.cap,a.threads,a.pps,a.timeout)<=0 or a.think_ms<0:p.error('Invalid budgets')
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads);engine()
    local=LocalPolicy(a)
    try:
        with Process(argv,a.output/'external.stderr.log',a.timeout,a.bot_cwd) as proc:
            client=Client(proc,a.think_ms)
            cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
            executable=Path(argv[0])
            if not executable.is_absolute() and a.bot_cwd:executable=a.bot_cwd/executable
            protocol=dict(config=cfg,model_sha256=rating.digest(a.model),champion_sha256=rating.digest(a.champion) if a.champion else None,
                external_info=proc.info,external_executable_sha256=rating.digest(executable) if executable.is_file() else None,
                note='TBP MVP masked context; known bag for native, external may lose phase on reset; equal simulated PPS, not equal compute. External think delay is minimum requested wait, not a hard deadline. No pending garbage transmitted.')
            atomic_json(a.output/'protocol.json',protocol)
            games=[]
            # Separate database; policy configuration is part of competitor ID.
            local_id=identity(dict(model=protocol['model_sha256'],champion=protocol['champion_sha256'],policy=a.policy,
                config={k:cfg[k] for k in ('depth','simulations','batch_leaves','dqn_rounds','root_width','scenarios','dqn_time_ms','guide_weight','guide_temperature')}))
            bot_id=identity(dict(argv=argv,info=proc.info,sha256=protocol['external_executable_sha256'],think_ms=a.think_ms))
            ladder=a.ladder or a.output/'ladder.sqlite3'
            ladder_protocol='tbp-equal-pps-v1:'+identity(dict(cap=a.cap,pps=a.pps,context='mvp-masked'))
            with closing(rating.connect(ladder,protocol=ladder_protocol)) as db:
                with db:
                    for id,name,kind,path in ((local_id,a.policy+'-'+local_id[:8],'native',a.model),
                        (bot_id,proc.info.get('name','TBP')+'-'+bot_id[:8],'tbp',json.dumps(argv))):
                        db.execute("INSERT OR IGNORE INTO competitors(id,name,kind,path) VALUES(?,?,?,?)",(id,name,kind,path))
                atomic_json(a.output/'competitors.json',dict(local=local_id,external=bot_id,ladder=str(ladder.resolve()),protocol=ladder_protocol))
                for profile in a.profiles:
                    for seed in range(a.seed,a.seed+a.episodes):
                        for seat in (0,1):
                            first,second=(local_id,bot_id) if seat==0 else (bot_id,local_id)
                            prior=db.execute('SELECT details FROM games WHERE first=? AND second=? AND profile=? AND seed=?',(first,second,profile,seed)).fetchone()
                            g=json.loads(prior[0]) if prior else game(a,local,client,seed,profile,seat)
                            games.append(g)
                            rating.record(db,first,second,profile,seed,g['local' if seat==0 else 'external']['outcome'],g)
                            stats=dict(local=summary([x['local'] for x in games]),external=summary([x['external'] for x in games]),
                                resets=sum(x['external']['resets'] for x in games),
                                rejected_moves=sum(x['external']['rejected_moves'] for x in games),
                                forfeits=sum(x['external']['forfeits'] for x in games))
                            atomic_json(a.output/'results.json',dict(games=games,summary=stats))
                            print('TBP',json.dumps(g),flush=True)
    finally:local.close()

if __name__=='__main__':main()
