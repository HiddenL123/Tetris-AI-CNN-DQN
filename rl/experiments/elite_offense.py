"""Manual, matched 2x2 DQN pilot. No training unless --execute is supplied."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import torch
from curriculum.run_curriculum_v6 import atomic_json, read_json
from evaluation import elite_offense as diagnostics
from evaluation.run_frozen_elo import read_panel
from evaluation.training_panel import training_panel
from tetris_ai import native_search
from tetris_ai.collection_io import writer_lock
from tetris_ai.elite import Opponents, check_lr, guard_optimizer, validate_pool
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch, OPPONENTS
from tetris_ai.rating import digest

ORDER = 'BDAC'
RECOVERY = Path('logs/dqn-recovery-12500-run02')
DEFAULT_OUTPUT = Path('logs/elite-offense-01')


def parser():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true',help='Manually authorize this launch')
    mode.add_argument('--plan-only','--dry-run',action='store_true',help='Print verified configuration (default)')
    p.add_argument('--resume',action='store_true',help='Use saved plan from --output, no overrides')
    p.add_argument('--verify',action='store_true',help='CPU forward passes and opponent actions only')
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--state-root',type=Path,default=Path('D:/Tetris_AI_states'))
    p.add_argument('--start',type=Path,default=RECOVERY/'model_step50000.pth')
    p.add_argument('--branches',default=ORDER,help='Subset of BDAC, e.g. B or BD')
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--first-seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--interval',type=int,default=5000)
    p.add_argument('--lr',type=float,default=1e-6)
    p.add_argument('--attack-weight',type=float,default=.05)
    p.add_argument('--pool',type=Path,default=Path('rl/experiments/elite_pool.json'))
    p.add_argument('--speed',type=float,default=1.,help='Opponent speed multiplier, all arms')
    p.add_argument('--elo-seeds',type=int,default=1,help='Frozen matched seeds per profile, 0 disables')
    p.add_argument('--elo-seed',type=int,default=914520,help='First frozen benchmark seed')
    p.add_argument('--tactical-bank',type=Path,help='Add one certified training node per optimizer update')
    p.add_argument('--tactical-weight',type=float,default=.1,help='Auxiliary ranking loss coefficient with --tactical-bank')
    p.add_argument('--curriculum-retention',action='store_true',
                   help='Also evaluate 1,250 curriculum cases per checkpoint (off by default)')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    return p


def pools(filename,speed):
    raw = read_json(filename)
    def heuristics(probability):
        return [dict(kind='heuristic',name=name,probability=probability/len(OPPONENTS),
                     speed=speed,path=None,sha256=None) for name in OPPONENTS]
    classic = heuristics(1.)
    elite = [dict(e,kind='cnn',speed=speed) for e in raw['cnns']]
    if not elite or not 0 <= raw['heuristic_probability'] < 1:
        raise ValueError('Require at least one CNN and valid heuristic share')
    if raw['heuristic_probability']:
        elite.extend(heuristics(raw['heuristic_probability']))
    validate_pool(elite)
    validate_pool(classic)
    return dict(heuristic=classic,elite=elite)


def make_plan(a):
    check_lr(a.lr,[dict(lr=a.lr)])
    if not a.branches or len(set(a.branches))!=len(a.branches) or set(a.branches)-set(ORDER):
        raise ValueError('Choose distinct branches from BDAC')
    if min(a.steps,a.interval,a.seeds)<1 or a.elo_seeds<0 or not 0<a.attack_weight<math.inf:
        raise ValueError('Invalid pilot settings')
    if a.first_seed<0 or a.first_seed+a.seeds>2**32:
        raise ValueError('Invalid training seeds')
    initial = torch.load(a.start,map_location='cpu',weights_only=True)
    if initial.get('algorithm')=='ppo' or initial.get('format_version') not in (4,5):
        raise ValueError('Provide compatible DQN weights')
    arch = initial.get('architecture','classic')
    if arch not in ('combined_pruned_v1','classic'):
        raise ValueError('Use an unmodified recovery model or classic CNN')
    load_multiplayer_weights(a.start,'cpu')
    seed_list = list(range(a.first_seed,a.first_seed+a.seeds))
    branches = [b for b in ORDER if b in a.branches]
    model_hash = digest(a.start)
    roster = pools(a.pool,a.speed)
    for e in roster['elite']:
        if e['kind']=='cnn' and Path(e['path']).resolve()==a.start.resolve() and model_hash!=e['sha256']:
            raise ValueError('Starting weights changed')
    benchmark = Path('benchmarks/v1')
    manifest,_ = read_panel(benchmark)
    cfg = dict(quick=training_panel(),quick_cap=manifest['cap'] if a.elo_seeds else 300,
               seed=20000,solo_cap=1000,shared_panel=bool(a.elo_seeds),
               curriculum_retention=a.curriculum_retention,bank_configs={},
               elo_seed=a.elo_seed,elo_seeds=a.elo_seeds,benchmark=str(benchmark),
               benchmark_hash=digest(benchmark/'manifest.json'))
    if a.curriculum_retention:
        cfg.update(natural='datasets/backward-certified-20261213',external='datasets/backward-independent-20261214')
        cfg['bank_configs'] = {k:digest(Path(cfg[k])/'external_config.json') for k in ('natural','external')}
    # Pin recovery defaults, including fixed epsilon, without importing training state.
    recovery = read_json(RECOVERY/'config.json')
    fields = ('memory','warmup','batch_size','candidate_batch_size','train_every','episode_window',
              'init_epsilon','teacher_probability','teacher_steps','vary_rules','max_pieces',
              'recovery_probability','profile','opponent','player_pps','threads','search_backend',
              'epsilon_decay_steps','epsilon_final_steps')
    common = {k:recovery[k] for k in fields}
    common.update(steps=a.steps,learning_rate=a.lr,log_every=a.interval,save_every=a.interval,
                  self_play_probability=0.,self_play_every=0,eval_every=0,save_best_checkpoint=False,
                  architecture=arch,observation_version=initial['format_version'],
                  recovery_weight=initial['recovery_weight'],device=a.device)
    state_dir = a.state_root.resolve()/a.output.resolve().name
    if state_dir==a.output.resolve():
        raise ValueError('Use separate state and report directories')
    plan = dict(version=1,source=str(a.start),source_hash=model_hash,model_config=initial.get('model_config'),
                device=a.device,output=str(a.output.resolve()),state_dir=str(state_dir),
                common=common,discount=.99,target_sync=1000,n_step=1,optimizer='fresh Adam',
                pools=roster,branches={b:dict(pool='elite' if b in 'BD' else 'heuristic',
                attack_weight=a.attack_weight if b in 'CD' else 0.) for b in branches},
                seeds=seed_list,placements=len(branches)*a.seeds*a.steps,evaluation=cfg)
    if a.tactical_bank:
        from rl.tactical_retention import open_bank
        bank = open_bank(a.tactical_bank,a.tactical_weight)
        plan['tactical'] = dict(path=str(a.tactical_bank),signature=bank.signature(),
                                weight=a.tactical_weight,margin=.12)
    return plan


def validate_plan(plan,root):
    cfg = plan['evaluation']
    if plan['output']!=str(root.resolve()) or plan['version']!=1 or digest(plan['source'])!=plan['source_hash']:
        raise ValueError('Plan, output or source mismatch')
    for pool in plan['pools'].values():validate_pool(pool)
    if training_panel()!=cfg['quick'] or digest(Path(cfg['benchmark'])/'manifest.json')!=cfg['benchmark_hash']:
        raise ValueError('Evaluation roster changed')
    read_panel(Path(cfg['benchmark']))
    for k,value in cfg['bank_configs'].items():
        if digest(Path(cfg[k])/'external_config.json')!=value:raise ValueError('Changed retention bank')
    lr = plan['common']['learning_rate']
    check_lr(lr,[dict(lr=lr)])


def trainer_args(plan,branch,seed,folder,state_file,resume):
    from rl.run_train import parser as trainer_parser
    args = trainer_parser().parse_args([])
    vars(args).update(plan['common'])
    arm = plan['branches'][branch]
    args.seed, args.output = seed,str(folder)
    args.elite_spec = dict(branch=branch,seed=seed,source_hash=plan['source_hash'],
                           pool=plan['pools'][arm['pool']],attack_weight=arm['attack_weight'],
                           lr=args.learning_rate,state_file=str(state_file),
                           plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest())
    if 'tactical' in plan:
        args.elite_spec['tactical'] = plan['tactical']
    if resume:
        args.resume = str(state_file)
        args.learning_rate = args.init_epsilon = None
    else:
        args.init_weights = plan['source']
    return args


def verify(plan):
    """No optimizer or replay updates. Exercise the real enemy action path."""
    from unittest.mock import patch
    from tetris_ai.ddqn_agent import DDQNAgent
    torch.set_num_threads(1)
    native_search.set_backend(plan['common']['search_backend'])
    model = load_multiplayer_weights(plan['source'],'cpu')
    agent = DDQNAgent(model=model,device='cpu',mem_size=2,replay_start_size=2)
    lr = plan['common']['learning_rate']
    for group in agent.model.optimizer.param_groups:group['lr']=lr
    guard_optimizer(agent.model.optimizer,lr)
    if agent.model.optimizer.state or agent.step or len(agent.memory):raise ValueError('Expected fresh state')
    for a,b in zip(agent.model.parameters(),agent.target_model.parameters()):
        if not torch.equal(a,b):raise ValueError('Target initialization mismatch')
    state = {}
    spec = dict(pool=plan['pools']['elite'],attack_weight=0.)
    pool = Opponents(spec,42,'cpu',state)
    for name,enemy in pool.models.items():
        env = BattleMatch('balanced','mixed',42,2,observation_version=model.observation_version)
        state['active']=name
        env.style=name
        env.enemy_pps=next(e['speed'] for e in spec['pool'] if e['name']==name)
        active=pool.select(env,resume=True)
        env.credit=max(0.,1.-env.enemy_pps)
        action,(_,seq) = next(iter(env.get_next_states().items()))
        with patch('tetris_ai.multiplayer.heuristic_choice',side_effect=AssertionError('CNN fallback')), \
             patch.object(active,'batch_predict',wraps=active.batch_predict) as predict, \
             patch.object(env.enemy,'play_moves',wraps=env.enemy.play_moves) as played:
            env.step(action,seq,opponent_model=active)
            if (not predict.call_count or played.call_count!=predict.call_count or
                    env.exposure_counts['cnn_decisions']!=predict.call_count):
                raise RuntimeError('Missing neural placements: '+name)
        print('Verified',name,enemy.architecture,predict.call_count,'CNN decisions')
    print('Fresh optimizer LR',lr,'updates',len(agent.model.optimizer.state))


def checkpoints(steps,interval):
    return [*range(interval,steps,interval),steps]


def execute(plan,root,resume):
    from rl.run_train import train
    from tetris_ai.logs import CustomTensorBoard
    cfg = plan['common']
    if plan['device']=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    native_search.set_backend(cfg['search_backend'])
    validate_plan(plan,root)
    state_dir = Path(plan['state_dir'])
    if not resume and (root.exists() or state_dir.exists()):
        raise FileExistsError('Choose unused output and state directories, or resume the saved plan')
    if not resume:
        # Estimate using a comparable full replay, with room for atomic replacement.
        reference = RECOVERY/'checkpoint_latest.pt'
        runs = len(plan['seeds'])*len(plan['branches'])
        cases = len(checkpoints(cfg['steps'],cfg['save_every']))
        weights_bytes = runs*(cases+1)*Path(plan['source']).stat().st_size
        full_bytes = (runs+1)*reference.stat().st_size if reference.exists() else 0
        for folder,size in ((state_dir,full_bytes),(root.resolve(),weights_bytes)):
            existing = next(p for p in folder.parents if p.exists())
            if shutil.disk_usage(existing).free < size:
                raise OSError(f'Insufficient estimated space at {existing} for {size} bytes')
    panels = diagnostics.banks(plan['evaluation'])
    signature = {k:bank.signature() for k,(bank,_) in panels.items()}
    if not resume:
        root.mkdir(parents=True)
        state_dir.mkdir(parents=True)
        atomic_json(root/'plan.json',plan)
        atomic_json(root/'banks.json',signature)
        atomic_json(state_dir/'owner.json',dict(output=plan['output'],plan=digest(root/'plan.json')))
    if (read_json(root/'banks.json')!=signature or read_json(state_dir/'owner.json')!=
            dict(output=plan['output'],plan=digest(root/'plan.json'))):
        raise ValueError('Resume inputs or training-state directory changed')
    with writer_lock(root/'pilot.lock'):
        run_id = digest(root/'plan.json')
        for seed in plan['seeds']:
            for branch in plan['branches']:
                folder = root/branch/f'seed_{seed}'
                state = state_dir/branch/f'seed_{seed}'/'checkpoint_latest.pt'
                state.parent.mkdir(parents=True,exist_ok=True)
                status = dict(branch=branch,seed=seed)
                if digest(root/'plan.json')!=run_id:
                    raise ValueError('Saved plan changed during the experiment')
                if not (folder/'trained.json').exists():
                    if (folder/'exposure.json').exists() and read_json(folder/'exposure.json')['step'] and not state.exists():
                        raise FileNotFoundError('Missing full continuation state: '+str(state))
                    atomic_json(root/'status.json',dict(status,phase='training'))
                    train(trainer_args(plan,branch,seed,folder,state,state.exists()))
                    atomic_json(folder/'trained.json',dict(step=cfg['steps'],state=str(state)))
                for step in checkpoints(cfg['steps'],cfg['save_every']):
                    path = folder/(f'model_step{step}.pth' if step%cfg['save_every']==0 else 'model_final.pth')
                    out = folder/'evaluation'/str(step)
                    if (out/'logged.json').exists():
                        if digest(path)!=read_json(out/'identity.json')['sha256']:
                            raise ValueError('Evaluated checkpoint changed')
                        continue
                    atomic_json(root/'status.json',dict(status,phase='evaluation',step=step))
                    result = diagnostics.evaluate(path,out,plan,panels)
                    log = CustomTensorBoard(str(folder))
                    try:log.log(step,{'evaluation':dict(diagnostics.flatten(result))})
                    finally:log.close()
                    diagnostics.report(root)
                    atomic_json(out/'logged.json',dict(step=step))
        atomic_json(root/'status.json',dict(phase='complete'))


def main():
    import sys
    p = parser()
    a = p.parse_args()
    if a.verify and a.execute:p.error('--verify is read-only')
    if a.resume:
        if any(x.startswith('--') and x.split('=')[0] not in
               ('--output','--resume','--execute','--verify','--dry-run','--plan-only') for x in sys.argv[1:]):
            p.error('Resume restores the saved configuration. Only specify --output and mode flags.')
        plan = read_json(a.output/'plan.json')
        validate_plan(plan,a.output)
    else:plan = make_plan(a)
    print(json.dumps(plan,indent=2),flush=True)
    if a.verify or a.execute:verify(plan)
    if a.execute:execute(plan,a.output,a.resume)
    else:print('Plan only. No training started.')


if __name__=='__main__':main()
