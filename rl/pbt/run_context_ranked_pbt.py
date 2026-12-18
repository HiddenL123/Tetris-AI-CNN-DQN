"""Six-learner ranked PBT, continuing standalone Context-Spatial150k learning state."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json
from evaluation.run_final_validation import digest,metrics
from rl.pbt.run_dqn_pbt import prune_checkpoint
from tetris_ai.ranked_pbt import allocation,audited_copy
from tetris_ai.pbt import score

SOURCE=ROOT/'logs/context-spatial-continue150k-20261206/training'


def sources_200k(out):
    """Two180k endpoints plus the distinct older slot5 lineage; no weight surgery."""
    entries=[]
    for name,step,rate in [('context180k_rank2',180000,3e-6),('context180k_rank1',180000,3e-6),
                           ('context-ranked-pbt-20261206_rank3',160000,3e-5)]:
        folder=ROOT/'best_models'/name
        entries.append(dict(name=name,step=step,rate=rate,checkpoint=str(folder/'checkpoint.pt'),
            weight=str(folder/'model.pth'),chart_dir=str(out/'charts'/name)))
    return entries


def verify_sources(entries):
    import torch
    torch.set_num_threads(2)
    from tetris_ai.dqn_pbt import validate
    from tetris_ai.model import checkpoint_model_config
    signatures=[]
    for entry in entries:
        ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False)
        validate(ck,allow_frozen=True)
        if ck['step']!=entry['step'] or ck['architecture']!='context_spatial_v2':raise ValueError('Unexpected source step/architecture')
        if any(v!=.05 for _,v in ck['epsilon_val']):raise ValueError('Expected mature constant epsilon')
        if ck['optimizer']['param_groups'][0]['lr']!=entry['rate']:raise ValueError('Source rate metadata mismatch')
        weights=torch.load(entry['weight'],map_location='cpu',weights_only=True)
        if (weights.get('format_version')!=ck['format_version'] or weights.get('architecture')!=ck['architecture']
                or checkpoint_model_config(weights)!=checkpoint_model_config(ck)) or any(
                not torch.equal(value,weights['state_dict'][key]) for key,value in ck['online'].items()):
            raise ValueError('Source weights do not match full learning state')
        frozen=ck['training_state']['frozen_opponents']
        signatures.append((ck['format_version'],checkpoint_model_config(ck),frozen['probability'],
            tuple(e['sha256'] for e in frozen['entries']),
            tuple(ck['config'].get(k) for k in ('batch_size','train_every','memory','warmup','recovery_weight',
                'teacher_probability','teacher_steps','profile','opponent','vary_rules'))))
        del ck,weights
    if any(s!=signatures[0] for s in signatures[1:]):raise ValueError('Source learning controls/config/opponent pools differ')
    return signatures[0]


def initialize(args):
    import torch
    from tetris_ai.frozen_opponents import FrozenOpponents
    ck=torch.load(args.source,map_location='cpu',weights_only=False)
    if ck['architecture']!='context_spatial_v2':raise ValueError('Expected standalone architecture')
    if args.smoke:ck['step']=150000  # Synthetic sync boundary; smoke replay contains only12 transitions.
    if ck['step']!=150000:raise ValueError('Expected150k full checkpoint')
    # Active epsilon was already.05; normalize the future-equivalent schedule for archive rebasing.
    ck['epsilon_val']=[(0,.05),(1000000,.05)]
    ck['config'].update(eval_every=0,save_best_checkpoint=False,self_play_every=0,self_play_probability=0.)
    for key in list(ck['training_state']):
        if key.startswith('best_') or key=='last_validation_step':ck['training_state'].pop(key)
    frozen=FrozenOpponents.from_config(dict(probability=.25,models=json.loads(args.opponents.read_text()),seed=113100),'cpu')
    ck['training_state']['frozen_opponents']=frozen.state
    # Subsequent audited branching resets matches and chooses the active frozen opponent.
    ck['opponent']=None
    args.output.mkdir(parents=True,exist_ok=True)
    torch.save(ck,args.output/'checkpoint_latest.pt')
    torch.save(dict(format_version=ck['format_version'],architecture=ck['architecture'],model_config=ck['model_config'],
        recovery_weight=ck['config']['recovery_weight'],state_dict=ck['online']),args.output/'model.pth')
    write_json(args.output/'initialization.json',dict(source=str(args.source),step=ck['step'],
        weights_target_optimizer_replay_preserved=True,epsilon=.05,new_frozen_probability=.25,smoke=args.smoke))


def prepare(args):
    import torch
    donor=torch.load(args.donor,map_location='cpu',weights_only=False)
    recipient=torch.load(args.recipient,map_location='cpu',weights_only=False) if args.recipient else donor
    result,audit=audited_copy(recipient,donor,args.rate,args.step,seed=args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/'checkpoint_latest.pt'
    if target.exists():raise FileExistsError(target)
    torch.save(result,target);write_json(args.output/'copy_audit.json',audit)


def fingerprint(path):
    """Tensor identity, independent of torch ZIP filenames/serialization headers."""
    import torch
    data=torch.load(path,map_location='cpu',weights_only=True);h=hashlib.sha256()
    for key,value in sorted(data['state_dict'].items()):
        h.update(key.encode());h.update(str((value.dtype,tuple(value.shape))).encode());h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def supervise(args):
    out=args.output.resolve()
    if not args.smoke and shutil.disk_usage(out.parent).free<12*2**30:raise OSError('Need12GiB free for six full-state branches and protected archives')
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={},members={})
    write_json(out/'status.json',status)
    if args.smoke and args.continue_200k:raise ValueError('Use ordinary smoke;200k sources are real full states')
    continued=sources_200k(out) if args.continue_200k else []
    if continued:verify_sources(continued)
    source=Path(continued[0]['checkpoint']) if continued else ((ROOT/'logs/context-spatial-full-smoke-20261206/context_spatial_v2/checkpoint_latest.pt') if args.smoke else SOURCE/'checkpoint_latest.pt')
    rounds=([185000,190000,195000,200000] if continued else ([150004] if args.smoke else [155000,160000]))
    selection_seed=115000 if continued else (114000 if args.smoke else 112000)
    confirmation_seed=115100 if continued else (114010 if args.smoke else 112100)
    pooldir=out/'opponents';pooldir.mkdir()
    for name in ('pilot_primary_10k_classic','pilot_primary_10k_residual','pilot_secondary_5k_classic','v4_final','v5_final'):
        shutil.copy2(ROOT/'best_models'/name/'model.pth',pooldir/(name+'.pth'))
    training_pool=[str(p) for p in sorted(pooldir.glob('*.pth')) if p.stem!='v5_final']
    write_json(out/'training_opponents.json',training_pool)
    write_json(out/'confirmation_opponents.json',training_pool+[str(pooldir/'v5_final.pth')])
    source_digest=digest(source)
    source_hashes={e['checkpoint']:digest(e['checkpoint']) for e in continued} if continued else {str(source):source_digest}
    write_json(out/'protocol.json',dict(source=str(source),source_bytes=source.stat().st_size,source_sha256=source_digest,rounds=rounds,
        sources=continued,source_hashes=source_hashes,
        total_new_placements=120000 if continued else (24 if args.smoke else 60000),
        mutation_rates=[3e-6,1e-5,3e-5],initial_allocation=[3,2,1] if continued else None,
        initial_rates=None if continued else [3e-6,1e-5,3e-5]*2,
        initialization=('Rank3 sources on the new selection panel; allocate3/2/1 seeded full-learning-state branches. '
            'Older160k donor rebased to180k at aligned sync phase, with no claim of20k extra experience.' if continued else
            'Six seeded full-learning-state branches of150k; preserve online,target,Adam moments,replay; reset match/random streams.'),
        copying='After first round protect top3 distinct tensors including source; allocate3/2/1 descendants, preserve target-sync phase and recipient streams.',
        epsilon='Constant.05, equivalent to the inherited schedule beyond100k.',
        opponents='25% fixed current archived CNNs;75% mixed heuristics. V5final excluded from training.',
        selection=dict(seed=selection_seed,games=33,cap=2 if args.smoke else 300),
        confirmation=dict(seeds=[confirmation_seed] if args.smoke else [confirmation_seed,confirmation_seed+1],
            games=39 if args.smoke else 78,cap=2 if args.smoke else 500),
        caveat='PBT, lower rates and opponent mix change together; not isolated proof of architecture or copying benefit.',
        smoke=args.smoke))
    def run(name,command,folder):
        if not args.smoke and shutil.disk_usage(out).free<2*2**30:raise OSError('Less than2GiB free; checkpoint-safe stop before next stage')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    def evaluate(entry,label,confirmation=False):
        folder=out/('confirmation' if confirmation else 'selection')/label
        episodes=1 if args.smoke or not confirmation else 2
        run(('confirm_' if confirmation else 'select_')+label,['-m','rl.experiments.run_opponent_pilot','--panel-model',entry['weight'],
            '--panel-opponents',str(out/('confirmation_opponents.json' if confirmation else 'training_opponents.json')),
            '--panel-seed',str(confirmation_seed if confirmation else selection_seed),'--panel-episodes',str(episodes),
            '--panel-max-pieces','2' if args.smoke else ('500' if confirmation else '300'),
            '--output',str(folder/'results.json')],folder)
        data=json.loads((folder/'results.json').read_text())
        if not data['complete'] or len(data['games'])!=(39*episodes if confirmation else 33):raise RuntimeError('Incomplete panel')
        result=metrics(data['games'])
        if not confirmation:
            from tetris_ai.logs import CustomTensorBoard
            writer=CustomTensorBoard(entry['chart_dir']);writer.log(entry['step'],{'validation_selection':dict(
                win_rate=result['win_rate'],wins=result['outcomes']['win'],losses=result['outcomes']['loss'],
                caps=result['outcomes']['capped'],attack_per_piece=result['attack_per_piece'])});writer.close()
        return list(score(data['games'])),result
    def archive(candidates,step):
        chosen=[];seen=set()
        for c in sorted(candidates,key=lambda c:(c['score'],c['name']),reverse=True):
            identity=fingerprint(c['weight'])
            if identity in seen:continue
            seen.add(identity);chosen.append(c)
            if len(chosen)==3:break
        if len(chosen)!=3:raise RuntimeError('Need3 distinct trained candidates for ranked allocation')
        result=[]
        for rank,c in enumerate(chosen,1):
            folder=out/'archive'/f'step_{step}'/f'rank{rank}';folder.mkdir(parents=True)
            os.link(c['checkpoint'],folder/'checkpoint_latest.pt')
            shutil.copy2(c['weight'],folder/'model.pth')
            item=dict(c,checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth'))
            write_json(folder/'selection.json',item);result.append(item)
        write_json(out/'top_three.json',result);return result
    try:
        if continued:
            sources=continued
            for entry in sources:entry['score'],entry['selection']=evaluate(entry,entry['name'])
            champions=sorted(sources,key=lambda c:(c['score'],c['name']),reverse=True)
        else:
            folder=out/'sources'/'context150k'
            run('initialize',['-m','rl.pbt.run_context_ranked_pbt','--initialize','--source',str(source),
                '--opponents',str(out/'training_opponents.json'),'--output',str(folder)]+(['--smoke'] if args.smoke else []),folder)
            baseline=dict(name='source150k',step=150000,rate=1e-5,checkpoint=str(folder/'checkpoint_latest.pt'),
                weight=str(folder/'model.pth'),chart_dir=str(out/'charts/source150k'))
            baseline['score'],baseline['selection']=evaluate(baseline,'source150k')
            sources=[baseline];champions=[baseline]
        members=[]
        for generation,step in enumerate(rounds):
            old_members=members;members=[]
            assignments=([dict(slot=i+1,champion=baseline,rate=rate) for i,rate in enumerate([3e-6,1e-5,3e-5]*2)]
                if generation==0 and not continued else allocation(champions,generation))
            start=(180000 if continued else 150000) if generation==0 else rounds[generation-1]
            for a in assignments:
                slot=a['slot'];folder=out/f'slot{slot}'/f'branch_{start}'
                command=['-m','rl.pbt.run_context_ranked_pbt','--prepare','--donor',a['champion']['checkpoint'],
                    '--rate',str(a['rate']),'--step',str(start),'--output',str(folder)]
                if generation==0:command+=['--seed',str((115200 if continued else 113200)+slot)]
                else:command+=['--recipient',old_members[slot-1]['checkpoint']]
                run(f'copy_slot{slot}_{step}',command,folder)
                if generation:prune_checkpoint(old_members[slot-1]['checkpoint'],out)
                members.append(dict(name=f'slot{slot}_{step}',slot=slot,rate=a['rate'],step=step,
                    ancestor=a['champion']['name'],checkpoint=str(folder/'checkpoint_latest.pt'),chart_dir=str(out/'charts'/f'slot{slot}')))
            for m in members:
                previous=Path(m['checkpoint']);folder=out/f'slot{m["slot"]}'/f'round_{step}'
                run('train_'+m['name'],['rl/run_train.py','--resume',str(previous),'--output',str(folder),'--steps',str(step),
                    '--save-every','0','--device','cuda','--threads','2','--search-backend','auto','--tensorboard-dir',m['chart_dir']],folder)
                m.update(checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model_final.pth'))
                prune_checkpoint(previous,out)
                m['score'],m['selection']=evaluate(m,m['name'])
                status['members'][str(m['slot'])]=dict(m);write_json(out/'status.json',status)
            previous_archive=champions;champions=archive(champions+members,step)
            for c in previous_archive:
                if Path(c['checkpoint']).is_relative_to(out/'archive'):prune_checkpoint(c['checkpoint'],out)
            write_json(out/f'round_{step}.json',dict(members=members,top_three=champions))
        summary={};seen=set()
        for entry in sources+champions:
            identity=fingerprint(entry['weight'])
            if identity in seen:continue
            seen.add(identity)
            _,result=evaluate(entry,entry['name'],confirmation=True);summary[entry['name']]=result
            write_json(out/'summary.json',dict(confirmation=summary,top_three=champions))
        if any(digest(path)!=value for path,value in source_hashes.items()):raise RuntimeError('Protected source checkpoint changed')
        if not args.smoke:
            from tools.models.model_archive import add
            for rank,entry in enumerate(champions,1):
                add(out.name+f'_rank{rank}',entry['weight'],entry['checkpoint'],
                    f'Ranked PBT candidate selected at{rounds[-1]}; snapshot step{entry["step"]}; '
                    'not an automatic replacement for earlier champions. Confirmation results: '+str(out/'summary.json'))
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initialize',action='store_true');p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--continue-200k',action='store_true',help='Rank both180k endpoints plus older independent160k donor; six learners, four5k rounds')
    p.add_argument('--source',type=Path);p.add_argument('--opponents',type=Path)
    p.add_argument('--donor',type=Path);p.add_argument('--recipient',type=Path);p.add_argument('--rate',type=float)
    p.add_argument('--step',type=int);p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.initialize:initialize(a)
    elif a.prepare:prepare(a)
    else:supervise(a)
