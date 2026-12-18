"""Short warm-start DQN pilot: protected top-three archive, 3/2/1 descendants."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from evaluation.run_final_validation import digest, metrics
from rl.pbt.run_dqn_pbt import prune_checkpoint
from tetris_ai.pbt import score
from tetris_ai.ranked_pbt import allocation, audited_copy, warm_start

OLD = ROOT/'logs/dqn-onehot-pbt-20261205'
SOURCES = [
    ('champion150k', OLD/'champion130k_lr1e-05/round_150000/training/model_final.pth'),
    ('seed2_140k', ROOT/'logs/onehot-surgery-20261205/seed2_140k/model.pth'),
    ('seed2_160k', OLD/'seed2_140k_lr1e-05/round_160000/training/model_final.pth'),
]


def prepare(args):
    import torch
    from rl.run_train import save_checkpoint, save_weights
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/'checkpoint_latest.pt'
    if target.exists():
        raise ValueError('Refusing to overwrite branch')
    if args.warm_weights:
        config=json.loads((OLD/'champion130k_lr1e-05/round_150000/training/config.json').read_text())
        agent,env,candidates,config,opponent,state=warm_start(args.warm_weights,config,
            json.loads(args.opponents.read_text()),args.seed,args.rate)
        save_checkpoint(target,agent,env,candidates,config,opponent=opponent,training_state=state)
        save_weights(args.output/'model.pth',agent.model)
        write_json(args.output/'initialization.json',state['warm_start'])
    else:
        donor=torch.load(args.donor,map_location='cpu',weights_only=False)
        recipient=torch.load(args.recipient,map_location='cpu',weights_only=False) if args.recipient else donor
        result,audit=audited_copy(recipient,donor,args.rate,args.step,seed=args.seed)
        audit.update(donor=str(args.donor),recipient=str(args.recipient) if args.recipient else None)
        temp=target.with_suffix('.pt.tmp');torch.save(result,temp);temp.replace(target)
        write_json(args.output/'copy_audit.json',audit)


def supervise(out):
    if shutil.disk_usage(out.parent).free < 12*1024**3:
        raise OSError('Need12GiB free for bounded six-learner pilot')
    # Check names and weight hashes, never bulk-load full model/replay states.
    entries=[dict(name=n,source=str(p),sha256=digest(p),rate=1e-5) for n,p in SOURCES]
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={},members={})
    write_json(out/'status.json',status)
    def run(name,command,folder):
        if shutil.disk_usage(out).free < 3*1024**3:
            raise OSError('Less than3GiB free; stopping before next stage')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    pooldir=out/'opponents';pooldir.mkdir()
    for e in entries:
        shutil.copy2(e['source'],pooldir/(e['name']+'.pth'))
    repertoire=ROOT/'logs/repertoire/v4_v5_baseline_20261201'
    for name in ('v4_final','v5_final'):
        shutil.copy2(repertoire/(name+'.pth'),pooldir/(name+'.pth'))
    training_pool=[str(pooldir/(e['name']+'.pth')) for e in entries]+[str(pooldir/'v4_final.pth')]
    write_json(out/'training_opponents.json',training_pool)
    write_json(out/'confirmation_opponents.json',training_pool+[str(pooldir/'v5_final.pth')])
    write_json(out/'protocol.json',dict(sources=entries,allocation=[3,2,1],rates=[3e-6,1e-5,3e-5],
        rounds=[5000,10000],total_new_training_placements=60000,episode_window=100,
        initialization='All sources warm-start online weights, target=online, empty replay, fresh Adam; epsilon fixed.05; warmup2000.',
        training='25% frozen CNN matches;75% mixed heuristics. Original rewards, rules, teacher and recovery controls retained.',
        selection='33 matched games on seed98000, cap300;3 heuristics+4 current CNNs,3 profiles, swapped CNN seats. '
                  'Rank wins, then fewer losses, then attack/piece; keep top3 distinct weight snapshots across generations.',
        confirmation='78 matched games per distinct original source and final archived champion;99000-99001,cap500; '
                     'selection opponents plus V5 final excluded from training. Display wins/(wins+losses), caps separately.',
        archive='Top3 full states copied before obsolete population states are pruned; sources never touched.',
        copy='3/2/1 totals include one unchanged-rate descendant each. Transfer online/target/Adam/replay exactly; '
             'recipient streams retained, match/logging window reset. Rebase older archive step only at aligned1000-step sync boundaries.',
        caveat='Combined warm-start, opponent and PBT changes: not an isolated causal test of copying or one-hot encoding.'))
    def evaluate(entry,label,confirmation=False):
        folder=out/('confirmation' if confirmation else 'selection')/label
        pool=out/('confirmation_opponents.json' if confirmation else 'training_opponents.json')
        run('evaluate_'+label,['-m','rl.experiments.run_opponent_pilot','--panel-model',entry['weight'],
            '--panel-opponents',str(pool),'--panel-seed','99000' if confirmation else '98000',
            '--panel-episodes','2' if confirmation else '1','--panel-max-pieces','500' if confirmation else '300',
            '--output',str(folder/'results.json')],folder)
        data=json.loads((folder/'results.json').read_text())
        if not data['complete'] or len(data['games'])!=(78 if confirmation else 33):
            raise RuntimeError('Incomplete panel')
        summary=metrics(data['games'])
        if not confirmation:
            from tetris_ai.logs import CustomTensorBoard
            writer=CustomTensorBoard(entry['chart_dir'])
            writer.log(entry['step'],{'validation_selection':dict(win_rate=summary['win_rate'],
                wins=summary['outcomes']['win'],losses=summary['outcomes']['loss'],caps=summary['outcomes']['capped'],
                attack_per_piece=summary['attack_per_piece'],mean_peak_holes=summary['mean_peak_holes'])})
            writer.close()
        return list(score(data['games'])),summary
    def archive(candidates,step):
        ranked=sorted(candidates,key=lambda c:(c['score'],c['name']),reverse=True)
        chosen=[];seen=set()
        for c in ranked:
            h=digest(c['weight'])
            if h not in seen:
                chosen.append(c);seen.add(h)
            if len(chosen)==3:break
        result=[]
        for rank,c in enumerate(chosen,1):
            folder=out/'archive'/f'step_{step}'/f'rank{rank}';folder.mkdir(parents=True)
            shutil.copy2(c['checkpoint'],folder/'checkpoint_latest.pt')
            shutil.copy2(c['weight'],folder/'model.pth')
            item=dict(c,checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth'))
            write_json(folder/'selection.json',item);result.append(item)
        write_json(out/'top_three.json',result)
        return result
    try:
        champions=[]
        for i,e in enumerate(entries):
            folder=out/'sources'/e['name']
            run('warm_'+e['name'],['-m','rl.pbt.run_ranked_pbt','--prepare','--warm-weights',e['source'],
                '--opponents',str(out/'training_opponents.json'),'--seed',str(100100+i),
                '--rate','1e-5','--output',str(folder)],folder)
            c=dict(e,checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth'),step=0,
                   chart_dir=str(out/'charts'/('source_'+e['name'])))
            c['score'],c['selection']=evaluate(c,'source_'+e['name']);champions.append(c)
        sources=list(champions)
        # Initial allocation follows the already observed champion ordering requested by the user.
        members=[]
        for generation,step in enumerate((5000,10000)):
            old_members=members;members=[]
            for assignment in allocation(champions,generation):
                slot=assignment['slot'];folder=out/f'slot{slot}'/f'branch_{step-5000}'
                donor=assignment['champion']
                command=['-m','rl.pbt.run_ranked_pbt','--prepare','--donor',donor['checkpoint'],
                         '--rate',str(assignment['rate']),'--step',str(step-5000),'--output',str(folder)]
                if generation==0:command+=['--seed',str(100200+slot)]
                else:command+=['--recipient',old_members[slot-1]['checkpoint']]
                run(f'copy_slot{slot}_{step}',command,folder)
                if generation:
                    prune_checkpoint(old_members[slot-1]['checkpoint'],out)
                members.append(dict(name=f'slot{slot}_{step}',slot=slot,rate=assignment['rate'],
                    checkpoint=str(folder/'checkpoint_latest.pt'),ancestor=donor['name'],step=step,
                    chart_dir=str(out/'charts'/f'slot{slot}')))
            for m in members:
                previous=Path(m['checkpoint']);folder=out/f'slot{m["slot"]}'/f'round_{step}'
                run('train_'+m['name'],[str(ROOT/'rl/run_train.py'),'--resume',str(previous),'--output',str(folder),
                    '--steps',str(step),'--save-every','5000','--device','cuda','--threads','4','--search-backend','native',
                    '--tensorboard-dir',m['chart_dir']],folder)
                m.update(checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model_final.pth'))
                if not Path(m['checkpoint']).is_file():raise RuntimeError('Missing endpoint checkpoint')
                prune_checkpoint(previous,out)
                m['score'],m['selection']=evaluate(m,m['name'])
                status['members'][str(m['slot'])]=dict(m);write_json(out/'status.json',status)
            previous_archive=champions
            champions=archive(champions+members,step)
            for c in previous_archive:
                if Path(c['checkpoint']).is_relative_to(out/'archive'):
                    prune_checkpoint(c['checkpoint'],out)
            write_json(out/f'round_{step}.json',dict(members=members,top_three=champions))
        summary={};seen=set()
        for e in sources+champions:
            h=digest(e['weight'])
            if h in seen:continue
            seen.add(h)
            _,result=evaluate(e,e['name'],confirmation=True)
            summary[e['name']]=result
            write_json(out/'summary.json',dict(confirmation=summary,top_three=champions))
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:
        write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--prepare',action='store_true')
    p.add_argument('--warm-weights',type=Path);p.add_argument('--opponents',type=Path)
    p.add_argument('--donor',type=Path);p.add_argument('--recipient',type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--rate',type=float);p.add_argument('--step',type=int,default=0)
    args=p.parse_args()
    if args.prepare:prepare(args)
    else:supervise(args.output.resolve())
