"""Six-slot ranked PBT for two compatible pruned DQN champions.

Invoke with python -m rl.pbt.run_pruned_ranked_pbt.
Only trusted local full-state checkpoints created by this run are deserialized.
"""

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

from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from evaluation.run_final_validation import metrics
from rl.pbt.run_dqn_pbt import prune_checkpoint
from tetris_ai.pbt import score
from tetris_ai.ranked_pbt import RATES, allocation, audited_copy, warm_start

MODULE = 'rl.pbt.run_pruned_ranked_pbt'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(payload):
    h = hashlib.sha256()
    for name, tensor in sorted(payload['state_dict'].items()):
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def weights(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def initialize(a):
    from rl.run_train import save_checkpoint, save_weights
    config = json.loads(a.config.read_text())
    pool = json.loads(a.opponents.read_text())
    agent, env, candidates, cfg, opponent, state = warm_start(
        a.source, config, pool, a.seed, a.rate)
    if agent.step != 0:
        raise RuntimeError('Expected weights-only step zero')
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output / 'checkpoint_latest.pt'
    if target.exists():
        raise FileExistsError(target)
    save_checkpoint(target, agent, env, candidates, cfg, opponent=opponent,
                    training_state=state)
    save_weights(a.output / 'model.pth', agent.model)
    write_json(a.output / 'initialization.json', state['warm_start'])


def copy_state(a):
    import torch
    donor = torch.load(a.donor, map_location='cpu', weights_only=False)
    recipient = torch.load(a.recipient, map_location='cpu', weights_only=False)
    result, audit = audited_copy(recipient, donor, a.rate, a.step)
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output / 'checkpoint_latest.pt'
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_suffix('.pt.tmp')
    torch.save(result, temporary)
    temporary.replace(target)
    write_json(a.output / 'copy_audit.json', dict(audit, donor=str(a.donor),
                                               recipient=str(a.recipient)))


def supervise(a):
    from tetris_ai.model import checkpoint_model_config
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    if a.steps <= 0 or a.round_steps <= 0 or a.steps % a.round_steps or a.round_steps % 1000:
        raise ValueError('Steps must divide into rounds aligned to 1000-step target sync')
    if a.selection_episodes < 1 or a.confirmation_episodes < 1:
        raise ValueError('Evaluation episode counts must be positive')
    if set(range(a.selection_seed, a.selection_seed+a.selection_episodes)) & set(range(a.confirmation_seed, a.confirmation_seed+a.confirmation_episodes)):
        raise ValueError('Selection and confirmation seeds must be disjoint')
    sources = [p.resolve() for p in a.sources]
    signatures, source_fingerprints = [], []
    for p in sources:
        w = weights(p)
        if w.get('architecture') != 'combined_pruned_v1' or w.get('format_version') not in (4,5):
            raise ValueError(f'Expected combined_pruned_v1 weights: {p}')
        signatures.append((w['format_version'], checkpoint_model_config(w), w['recovery_weight']))
        source_fingerprints.append(fingerprint(w))
        del w
    if signatures[0] != signatures[1] or source_fingerprints[0] == source_fingerprints[1]:
        raise ValueError('Sources must be distinct weights with identical architecture/config/reward metadata')
    config = json.loads(a.config.read_text())
    if config.get('warmup', 2000) != 2000:
        raise ValueError('Expected inherited 2000-placement warmup')
    original_pool = [Path(p).resolve() for p in json.loads(a.opponents.read_text())]
    if not original_pool:
        raise ValueError('Expected a nonempty frozen CNN pool')
    heldout = [p.resolve() for p in a.heldout]
    protected = {str(p): sha(p) for p in sources + original_pool + heldout}
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 12 * 2**30:
        raise OSError('Need at least 12 GiB free before starting')
    out.mkdir()
    status = dict(status='running', stage='preflight', supervisor_pid=os.getpid(), stages={}, members={})
    write_json(out/'status.json', status)

    def run(name, command, folder):
        if shutil.disk_usage(out).free < 3 * 2**30:
            raise OSError('Less than 3 GiB free before ' + name)
        run_stage(out, status, name, [sys.executable, '-u', *map(str, command)], folder)

    def pin(p, name):
        dst = out/'opponents'/f'{name}.pth'
        shutil.copy2(p, dst)
        if sha(dst) != protected[str(p)]:
            raise RuntimeError('Source changed while copying: '+str(p))
        return str(dst)

    def check_protected():
        for p, h in protected.items():
            if sha(p) != h:
                raise RuntimeError('Protected source changed: '+p)

    def evaluate(entry, label, final=False):
        folder = out/('confirmation' if final else 'selection')/label
        poolfile = out/('confirmation_opponents.json' if final else 'training_opponents.json')
        episodes = a.confirmation_episodes if final else a.selection_episodes
        seed = a.confirmation_seed if final else a.selection_seed
        cap = a.confirmation_cap if final else a.selection_cap
        run(('confirm_' if final else 'select_')+label,
            ['-m','rl.experiments.run_opponent_pilot','--panel-model',entry['weight'],
             '--panel-opponents',poolfile,'--panel-seed',seed,'--panel-episodes',episodes,
             '--panel-max-pieces',cap,'--output',folder/'results.json'],folder)
        data = json.loads((folder/'results.json').read_text())
        expected = episodes*(9+6*len(json.loads(poolfile.read_text())))
        games = data['games']
        keys = {(g['seed'],g['profile'],g['opponent'],g['seat']) for g in games}
        if not data['complete'] or len(games)!=expected or len(keys)!=expected:
            raise RuntimeError('Incomplete or duplicate panel: '+label)
        summary = metrics(games)
        if not final and entry.get('chart_dir'):
            from tetris_ai.logs import CustomTensorBoard
            writer = CustomTensorBoard(entry['chart_dir'])
            values = dict(wins=summary['outcomes']['win'], losses=summary['outcomes']['loss'],
                          caps=summary['outcomes']['capped'], attack_per_piece=summary['attack_per_piece'],
                          mean_peak_holes=summary['mean_peak_holes'])
            if summary['win_rate'] is not None:
                values['win_rate'] = summary['win_rate']
            writer.log(entry['step'], {'validation_selection':values})
            writer.close()
        return dict(entry, score=list(score(games)), selection=summary) if not final else summary

    def archive(candidates, step):
        chosen, seen = [], set()
        for c in sorted(candidates, key=lambda x:(x['score'],x['name']), reverse=True):
            if c['fingerprint'] in seen:
                continue
            seen.add(c['fingerprint'])
            chosen.append(c)
            if len(chosen)==3:
                break
        if len(chosen)!=3:
            raise RuntimeError('Need three distinct ranked weight snapshots')
        result = []
        for rank,c in enumerate(chosen,1):
            folder = out/'archive'/f'step_{step}'/f'rank{rank}'
            folder.mkdir(parents=True)
            shutil.copy2(c['checkpoint'],folder/'checkpoint_latest.pt')
            shutil.copy2(c['weight'],folder/'model.pth')
            item = dict(c, checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth'))
            write_json(folder/'selection.json',item)
            result.append(item)
        write_json(out/'top_three.json',result)
        return result

    try:
        (out/'opponents').mkdir()
        pool = [pin(p, f'train_{i}_{p.stem}') for i,p in enumerate(original_pool)]
        confirmation = pool + [pin(p, f'heldout_{i}_{p.stem}') for i,p in enumerate(heldout)]
        write_json(out/'training_opponents.json',pool)
        write_json(out/'confirmation_opponents.json',confirmation)
        write_json(out/'training_config.json',config)
        rounds = list(range(a.round_steps,a.steps+1,a.round_steps))
        write_json(out/'protocol.json',dict(sources=[str(p) for p in sources],source_hashes=protected,
            population=6,initial_allocation=[3,3],seed_pairs=[a.seed+i for i in range(3)],
            rates=list(RATES),rounds=rounds,total_new_placements=6*a.steps,
            initialization='weights only, fresh Adam/replay, target=online, epsilon .05',
            opponent_probability=.25,selection_seed=a.selection_seed,selection_episodes=a.selection_episodes,
            confirmation_seed=a.confirmation_seed,confirmation_episodes=a.confirmation_episodes,
            selection_cap=a.selection_cap,confirmation_cap=a.confirmation_cap,
            copying='top three distinct archive candidates plus current endpoints; 3/2/1; no copy after final round',
            caveat='Population selection is not an independent final test; paired initial seeds are separate processes.'))
        baseline = []
        members = []
        for i,p in enumerate(sources):
            baseline.append(evaluate(dict(name=f'source{i+1}',weight=str(p),step=0,
                                         fingerprint=source_fingerprints[i]),f'source{i+1}'))
            for j,rate in enumerate(RATES):
                slot = i*3+j+1
                folder = out/f'slot{slot}'/'initial'
                run(f'initialize_{slot}',['-m',MODULE,'--initialize','--source',p,
                    '--config',out/'training_config.json','--opponents',out/'training_opponents.json',
                    '--seed',a.seed+j,'--rate',rate,'--output',folder],folder)
                member = dict(name=f'slot{slot}_0',slot=slot,rate=rate,step=0,
                    checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth'),
                    chart_dir=str(out/'charts'/f'slot{slot}'),ancestor=f'source{i+1}',
                    fingerprint=source_fingerprints[i],score=baseline[i]['score'],selection=baseline[i]['selection'])
                members.append(member)
        # Protect one initial full state for each source; these may remain strong donors.
        champions = []
        for m in (members[1],members[4]):
            folder = out/'archive'/'initial'/m['ancestor']; folder.mkdir(parents=True)
            shutil.copy2(m['checkpoint'],folder/'checkpoint_latest.pt')
            shutil.copy2(m['weight'],folder/'model.pth')
            champions.append(dict(m,name=m['ancestor'],checkpoint=str(folder/'checkpoint_latest.pt'),weight=str(folder/'model.pth')))
        for generation,step in enumerate(rounds):
            endpoints=[]
            for m in members:
                slot=m['slot']; previous=Path(m['checkpoint']); folder=out/f'slot{slot}'/f'round_{step}'
                run(f'train_{slot}_{step}',[ROOT/'rl/run_train.py','--resume',previous,'--output',folder,
                    '--steps',step,'--save-every',0,'--device','cuda','--threads',a.threads,
                    '--search-backend',a.search_backend,'--tensorboard-dir',m['chart_dir']],folder)
                ck=folder/'checkpoint_latest.pt'; w=folder/'model_final.pth'
                if not ck.is_file() or not w.is_file():
                    raise RuntimeError('Missing endpoint: '+str(folder))
                entry=dict(m,name=f'slot{slot}_{step}',step=step,checkpoint=str(ck),weight=str(w),
                           fingerprint=fingerprint(weights(w)))
                prune_checkpoint(previous,out)
                entry=evaluate(entry,entry['name']);endpoints.append(entry)
                status['members'][str(slot)]=entry;write_json(out/'status.json',status)
            old_archive=champions
            champions=archive(old_archive+endpoints,step)
            write_json(out/f'round_{step}.json',dict(members=endpoints,top_three=champions))
            for c in old_archive:
                prune_checkpoint(c['checkpoint'],out)
            if step==a.steps:
                break
            members=[]
            for plan in allocation(champions,generation):
                slot=plan['slot']; donor=plan['champion']; recipient=endpoints[slot-1]
                folder=out/f'slot{slot}'/f'branch_{step}'
                run(f'copy_{slot}_{step}',['-m',MODULE,'--copy-state','--donor',donor['checkpoint'],
                    '--recipient',recipient['checkpoint'],'--rate',plan['rate'],'--step',step,'--output',folder],folder)
                members.append(dict(recipient,rate=plan['rate'],checkpoint=str(folder/'checkpoint_latest.pt'),
                                    ancestor=donor['name']))
                prune_checkpoint(recipient['checkpoint'],out)
        summary={}; seen=set()
        for entry in baseline+champions:
            if entry['fingerprint'] in seen:
                continue
            seen.add(entry['fingerprint'])
            summary[entry['name']]=evaluate(entry,entry['name'],final=True)
            write_json(out/'summary.json',dict(confirmation=summary,top_three=champions))
        check_protected()
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as exc:
        status.update(status='failed',error=repr(exc))
        raise
    finally:
        write_json(out/'status.json',status)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--initialize',action='store_true')
    mode.add_argument('--copy-state',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sources',nargs=2,type=Path,default=[Path('best_models/combined_prune25_55k_20261208/model.pth'),Path('best_models/combined_prune25_5k_20261208/model.pth')])
    p.add_argument('--config',type=Path,default=Path('logs/combined-pruning-prepared-20261208/training_config.json'))
    p.add_argument('--opponents', type=Path, default=Path('best_models/training_opponents.json'))
    p.add_argument('--heldout',nargs='*',type=Path,default=[Path('best_models/v5_final/model.pth')])
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--round-steps',type=int,default=5000)
    p.add_argument('--seed',type=int,default=117200)
    p.add_argument('--selection-seed',type=int,default=117000)
    p.add_argument('--selection-episodes',type=int,default=1)
    p.add_argument('--confirmation-seed',type=int,default=117100)
    p.add_argument('--confirmation-episodes',type=int,default=3)
    p.add_argument('--selection-cap',type=int,default=300)
    p.add_argument('--confirmation-cap',type=int,default=500)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--search-backend',choices=['auto','native','python'],default='native')
    p.add_argument('--source',type=Path);p.add_argument('--donor',type=Path);p.add_argument('--recipient',type=Path)
    p.add_argument('--rate',type=float,choices=RATES);p.add_argument('--step',type=int,default=0)
    return p


if __name__=='__main__':
    args=parser().parse_args()
    if args.initialize:
        initialize(args)
    elif args.copy_state:
        copy_state(args)
    else:
        supervise(args)
