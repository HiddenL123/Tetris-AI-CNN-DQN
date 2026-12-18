"""Bounded, sequential evaluation after the authorized acquisition run completes."""
import json
from pathlib import Path
import subprocess
import sys
import time
from curriculum.run_curriculum_v6 import atomic_json, read_json, Bank, aggregate, digest

ROOT=Path(__file__).resolve().parents[2]


def run_plan(run, output, plan):
    output.mkdir(parents=True,exist_ok=True)
    status=dict(phase='starting',errors=[])
    def save(): atomic_json(output/'post_status.json',status)
    def command(name,args,timeout):
        status['phase']=name;save()
        with (output/(name+'.log')).open('a',encoding='utf8') as log:
            result=subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode: raise RuntimeError(f'{name}: exit {result.returncode}')
    refs=read_json(run/'checkpoint_references.json')
    checkpoints={'baseline':Path(plan['baseline'])}
    for step in (2000,5000,10000,15000,20000,25000):checkpoints[str(step)]=run/f'model_update{step}.pth'
    best_step=refs['best_natural']['step'];checkpoints.setdefault(str(best_step),run/refs['best_natural']['path'])
    try:
        bank=Path(plan['holdout_bank']);raw=Path(plan['holdout_raw'])
        if not (output/'external_holdout.json').exists():
            command('generate_holdout',['-m','curriculum.external.run_external_curriculum','generate',
                '--site','external/downstack-practice','--output',str(raw),'--count','1000','--attempts','5000',
                '--seed',str(plan['generation_seed']),'--pieces','5','--demonstrations'],600)
            command('certify_holdout',['-m','curriculum.external.run_external_curriculum','certify',
                '--base',plan['training_bank'],'--bank',str(bank),'--input',str(raw),'--external-only','--count','500',
                '--seed',str(plan['certification_seed']),'--threads','2','--exclude-bank',plan['training_bank'],'--exclude-mirrors'],3600)
            atomic_json(bank/'evaluation_only.json',dict(purpose='Independent external HOLDOUT; never add to training',
                excluded_training_bank=plan['training_bank'],generation_seed=plan['generation_seed'],
                limitation='Exact and mirrored board matches rejected; shared generator motifs still possible.'))
            import torch
            from tetris_ai import native_search
            from tetris_ai.model import load_multiplayer_weights
            torch.set_num_threads(2);native_search.set_backend('native')
            heldout=Bank(bank,cache=2);results={}
            if not heldout.refs['train']:raise ValueError('No independently certified holdout roots')
            with torch.inference_mode():
                for label,path in checkpoints.items():
                    model=load_multiplayer_weights(path,'cuda').eval()
                    results[label]=dict(path=str(path),sha256=digest(path),metrics=aggregate(heldout,heldout.refs['train'],model,'cuda'))
                    del model
                    atomic_json(output/'external_holdout_progress.json',results)
            atomic_json(output/'external_holdout.json',dict(n=len(heldout.refs['train']),results=results,
                use='Post-training diagnostic only; not checkpoint selection'))
    except Exception as exc:
        status['errors'].append(dict(phase=status.get('phase'),error=repr(exc)));save()
    # A small, frozen paired panel; no rating database is changed.
    try:
        if not (output/'competitive.json').exists():
            panel={label:checkpoints[label] for label in dict.fromkeys(['2000','10000','25000',str(best_step)])}
            competitive(panel,Path(plan['opponent']),plan['competitive_seed'],output)
    except Exception as exc: status['errors'].append(dict(phase='competitive',error=repr(exc)))
    status['phase']='complete_with_limitations' if status['errors'] else 'complete';save()


def competitive(checkpoints, opponent_path, seed, output):
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai.learning import board_health
    from tetris_ai.clear_counts import ClearCounts
    from evaluation.run_ladder import Counted
    torch.set_num_threads(2);native_search.set_backend('native')
    opponent=load_multiplayer_weights(opponent_path,'cuda').eval();games=[];started=time.monotonic()
    atomic_json(output/'competitive_protocol.json',dict(opponent=str(opponent_path),opponent_sha256=digest(opponent_path),
        checkpoints={k:dict(path=str(p),sha256=digest(p)) for k,p in checkpoints.items()},seeds=[seed,seed+1],
        profiles=['balanced','pressure'],swapped_seats=True,pps=1,cap=300,elo='Not estimated from this small panel'))
    with torch.inference_mode():
        for label,path in checkpoints.items():
            model=load_multiplayer_weights(path,'cuda').eval()
            for profile in ('balanced','pressure'):
                for game_seed in (seed,seed+1):
                    for swap in (False,True):
                        if time.monotonic()-started>1800: raise TimeoutError('Competitive diagnostic reached 30-minute budget')
                        a,b=(opponent,model) if swap else (model,opponent)
                        env=BattleMatch(profile,'balanced',game_seed,300,player_pps=1.,recovery_weight=a.recovery_weight,observation_version=a.observation_version)
                        env.set_opponent_model(b);counted=Counted(b);counts=[ClearCounts(),ClearCounts()];peaks=[0,0]
                        assert env.enemy_pps==env.player_pps==1.
                        while env.outcome is None:
                            es=list(env.get_next_states().items());q=a.batch_predict([v[0] for _,v in es],'cuda')
                            action,(_,seq)=es[max(range(len(q)),key=q.__getitem__)];before=counted.moves
                            env.step(action,seq,mode='realistic',opponent_model=counted)
                            counts[0].record(env.player.last_lines,env.player.last_spin)
                            assert counted.moves-before in (0,1)
                            if counted.moves>before:counts[1].record(env.enemy.last_lines,env.enemy.last_spin)
                            for i,board in enumerate((env.player,env.enemy)):peaks[i]=max(peaks[i],board_health(board.board[board.hidden_rows:])['holes'])
                        seat=int(swap);board=(env.player,env.enemy)[seat];moves=(env.pieces,counted.moves)[seat]
                        outcome={'win':'loss','loss':'win'}.get(env.outcome,env.outcome) if swap else env.outcome
                        assert board.generated==board.sent+board.cancelled
                        games.append(dict(checkpoint=label,profile=profile,seed=game_seed,seat=seat,outcome=outcome,pieces=moves,
                            generated=board.generated,sent=board.sent,peak_holes=peaks[seat],survived=not board.game_over,
                            tsd=counts[seat].counts['tspin_double'],tetrises=counts[seat].counts['tetris']))
                        atomic_json(output/'competitive_games.json',games)
            del model
    summary={}
    for label in checkpoints:
        group=[g for g in games if g['checkpoint']==label];pieces=sum(g['pieces'] for g in group)
        wins=sum(g['outcome']=='win' for g in group);losses=sum(g['outcome']=='loss' for g in group)
        summary[label]=dict(wins=wins,losses=losses,caps=sum(g['outcome']=='capped' for g in group),
            draws=sum(g['outcome']=='draw' for g in group),decided_win_rate=wins/(wins+losses) if wins+losses else None,
            generated_app=sum(g['generated'] for g in group)/max(1,pieces),sent_app=sum(g['sent'] for g in group)/max(1,pieces),
            tsd_per100=100*sum(g['tsd'] for g in group)/max(1,pieces),tetrises_per100=100*sum(g['tetrises'] for g in group)/max(1,pieces),
            mean_peak_holes=sum(g['peak_holes'] for g in group)/len(group),mean_pieces=pieces/len(group),survival=sum(g['survived'] for g in group)/len(group))
    atomic_json(output/'competitive.json',dict(summary=summary,limitation='Eight paired games per checkpoint; exploratory only. No Elo estimate.'))
