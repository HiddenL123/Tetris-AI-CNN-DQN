"""Six sequential DQN learners, full-state exploitation, bounded checkpoint storage."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import shutil
import sys
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json
from rl.pbt.run_ppo_pbt import plan_exploitations,load_selection_games,summarize_games
from tetris_ai.pbt import score

SOURCE=ROOT/'logs/cnn-fixed-heuristics-20261201-083148/checkpoint_latest.pt'
ROUNDS=(110000,120000,130000,140000)


def prune_checkpoint(path,root):
    """Only delete an obsolete full state created inside this new population."""
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root) or 'champion' in path.relative_to(root).parts or path.name!='checkpoint_latest.pt':
        raise ValueError('Refusing to prune protected or external checkpoint')
    if path.is_file():
        record=dict(path=str(path),bytes=path.stat().st_size,time=datetime.now(timezone.utc).isoformat())
        path.unlink()
        with (root/'pruned_states.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')


def prepare(args):
    import torch
    from tetris_ai.dqn_pbt import branch_checkpoint
    recipient=torch.load(args.recipient,map_location='cpu',weights_only=False)
    donor=torch.load(args.donor,map_location='cpu',weights_only=False) if args.donor else None
    branched=branch_checkpoint(recipient,args.rate,seed=args.training_seed,donor=donor,cuda=args.device=='cuda')
    args.output.mkdir(parents=True,exist_ok=True)
    destination=args.output/'checkpoint_latest.pt'
    if destination.exists():raise ValueError('Branch already exists')
    temporary=destination.with_suffix('.pt.tmp');torch.save(branched,temporary);temporary.replace(destination)
    best=args.recipient.parent/'model_best.pth'
    if best.exists():shutil.copy2(best,args.output/best.name)
    write_json(args.output/'lineage.json',dict(source=str(args.recipient),donor=str(args.donor) if args.donor else None,
        seed=args.training_seed,learning_rate=args.rate,step=branched['step']))


def supervise(out,onehot=False):
    import torch
    from tetris_ai.dqn_pbt import validate
    if shutil.disk_usage(out.parent).free<15*1024**3:raise OSError('Need15GiB free for bounded DQN population')
    sources=([(name,ROOT/'logs/onehot-surgery-20261205'/name/'checkpoint_latest.pt',step)
              for name,step in [('seed2_140k',140000),('seed1_140k',140000),('champion130k',130000)]]
             if onehot else [('protected_v4',SOURCE,100000)])
    rounds=(150000,160000,170000,180000) if onehot else ROUNDS
    selection_seed=96000 if onehot else 93000
    confirmation_seed=97000 if onehot else 94000
    for name,path,step in sources:
        checkpoint=torch.load(path,map_location='cpu',weights_only=False);validate(checkpoint)
        if checkpoint['step']!=step or checkpoint.get('architecture','classic')!=('classic_onehot' if onehot else 'classic'):
            raise ValueError('Unexpected source step or architecture: '+str(path))
        del checkpoint
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='prepare',supervisor_pid=os.getpid(),members={},stages={})
    write_json(out/'status.json',status)
    members=[dict(name=f'lr{lr:.0e}_seed{rep+1}',learning_rate=lr,seed=94700+idx*10+rep)
             for idx,lr in enumerate([1e-4,3e-5,1e-5]) for rep in range(2)]
    if onehot:
        members=[dict(name=f'{name}_lr{lr:.0e}',learning_rate=lr,seed=96700+idx*10+rep,source=str(path))
                 for idx,(name,path,_) in enumerate(sources) for rep,lr in enumerate([1e-5,3e-5])]
    write_json(out/'experiment.json',dict(sources=[dict(name=n,path=str(p),step=s) for n,p,s in sources],
        architecture='classic_onehot' if onehot else 'classic',algorithm='one-step Double DQN',rounds=rounds,
        alignment='Absolute steps retained; 130k source receives 20k before first150k round; 140k sources receive10k.' if onehot else None,
        population=members,selection_seeds=[selection_seed,selection_seed+1],confirmation_seeds=list(range(confirmation_seed,confirmation_seed+3)),
        controls='Original V4 observation4 (including historical opponent summaries), rewards, teacher/recovery, '
        'mixed heuristics/rules, epsilon, replay and target-sync settings unchanged; fresh independent training streams.',
        exploit='Copy online/target/Adam/replay including priorities and positions/epsilon and aligned step. '
        'Keep recipient global/environment streams; reset match, candidates and per-episode teacher state; clear logging accumulators.',
        selection='Same18 heuristic games, cap300 each round; top half protected. Donor must have >=3 additional wins '
        'AND >=3 fewer losses; operational gate, not significance. Mutate LR among1e-4/3e-5/1e-5.',
        retention='Keep latest full state per learner and protected selection champion. Prune only obsolete full states '
        'inside this new run after successor saves; preserve weights and evaluation logs. Original benchmarks untouched.',
        final='99-game matched panel per starting source and selected champion, cap500, all3 heuristics and4 repertoire models with swapped seats. '
        'Best starting source on selection panel starts as protected champion; no automatic promotion.'))
    def run(name,command,folder):
        if shutil.disk_usage(out).free<4*1024**3:raise OSError('Less than4GiB free; stopping before next stage')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    def select(name,weight,step):
        folder=out/'selection'/str(step)/name
        run(f'select_{name}_{step}',[str(ROOT/'evaluation/run_eval.py'),str(weight),'--episodes','2','--seed',str(selection_seed),
            '--max-pieces','300','--profile','all','--opponent','all','--device','cuda','--threads','4',
            '--search-backend','native','--output',str(folder/'games.json')],folder)
        return load_selection_games(folder/'games.json')
    try:
        champion=out/'champion';champion.mkdir();best_score=None;source_panels=[]
        for name,path,step in sources:
            weight=path.parent/('model.pth' if onehot else 'model_final.pth')
            source_panels.append((name,weight))
            source_games=select(name,weight,step)
            if best_score is None or score(source_games)>best_score:
                best_score=score(source_games)
                shutil.copy2(weight,champion/'model.pth')
                # External originals remain protected without duplicating their replay.
                write_json(champion/'selection.json',dict(member=name,step=step,score=best_score,checkpoint=str(path)))
        for member in members:
            folder=out/member['name']/'initial'
            run('prepare_'+member['name'],['-m','rl.pbt.run_dqn_pbt','--prepare','--recipient',member.get('source',str(SOURCE)),
                '--rate',str(member['learning_rate']),'--training-seed',str(member['seed']),
                '--output',str(folder),'--device','cuda'],folder)
            member['checkpoint']=str(folder/'checkpoint_latest.pt')
        for generation,step in enumerate(rounds):
            games={}
            for member in members:
                name=member['name'];previous=Path(member['checkpoint']);folder=out/name/f'round_{step}'/'training'
                run(f'train_{name}_{step}',[str(ROOT/'rl/run_train.py'),'--resume',str(previous),'--output',str(folder),
                    '--steps',str(step),'--save-every','10000','--device','cuda','--threads','4','--search-backend','native'],folder)
                latest=folder/'checkpoint_latest.pt';weight=folder/'model_final.pth'
                if not latest.is_file() or not weight.is_file():raise RuntimeError('Training did not save its endpoint')
                member.update(checkpoint=str(latest),weight=str(weight),round=step)
                # New full state is safely saved; old weights and records remain.
                prune_checkpoint(previous,out)
                games[name]=select(name,weight,step)
                member['selection']=summarize_games(games[name])
                if score(games[name])>best_score:
                    temporary=champion/'checkpoint_latest.pt.tmp'
                    shutil.copy2(latest,temporary);temporary.replace(champion/'checkpoint_latest.pt')
                    shutil.copy2(weight,champion/'model.pth');best_score=score(games[name])
                    write_json(champion/'selection.json',dict(member=name,step=step,score=best_score,
                        learning_rate=member['learning_rate'],checkpoint=str(champion/'checkpoint_latest.pt')))
                status['members'][name]=dict(member);write_json(out/'status.json',status)
            write_json(out/'selection'/str(step)/'summary.json',{m['name']:m['selection'] for m in members})
            if step!=rounds[-1]:
                decisions=plan_exploitations(members,games,generation)
                by_name={m['name']:m for m in members}
                for decision in decisions:
                    recipient=by_name[decision['recipient']];donor=by_name[decision['donor']]
                    old=Path(recipient['checkpoint']);folder=out/recipient['name']/f'round_{step}'/'exploit'
                    run(f'exploit_{recipient["name"]}_{step}',['-m','rl.pbt.run_dqn_pbt','--prepare',
                        '--recipient',str(old),'--donor',donor['checkpoint'],'--rate',str(decision['learning_rate']),
                        '--output',str(folder),'--device','cuda'],folder)
                    recipient.update(checkpoint=str(folder/'checkpoint_latest.pt'),learning_rate=decision['learning_rate'],
                                     exploited_from=donor['name'])
                    prune_checkpoint(old,out);status['members'][recipient['name']]=dict(recipient)
                write_json(out/'selection'/str(step)/'exploitation.json',dict(decisions=decisions))
                write_json(out/'status.json',status)
        summary={}
        for name,weight in source_panels+[('pbt_champion',champion/'model.pth')]:
            folder=out/'confirmation'/name
            run('confirm_'+name,['-m','rl.experiments.run_opponent_pilot','--panel-model',str(weight),'--panel-seed',str(confirmation_seed),
                '--panel-episodes','3','--panel-max-pieces','500','--output',str(folder/'results.json')],folder)
            data=json.loads((folder/'results.json').read_text())
            if not data['complete'] or len(data['games'])!=99:raise RuntimeError('Incomplete confirmation')
            summary[name]=dict(overall=summarize_games(data['games']),groups=data['summary'])
            write_json(out/'summary.json',dict(confirmation=summary,champion=json.loads((champion/'selection.json').read_text())))
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--recipient',type=Path);parser.add_argument('--donor',type=Path)
    parser.add_argument('--rate',type=float);parser.add_argument('--training-seed',type=int)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--onehot',action='store_true',help='Six branches from the three converted DQN sources, through180k')
    args=parser.parse_args()
    if args.prepare:prepare(args)
    else:supervise(args.output.resolve(),onehot=args.onehot)
