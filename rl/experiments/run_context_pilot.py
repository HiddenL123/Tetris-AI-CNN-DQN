"""Sequential, bounded classic/residual comparison; no PBT exploitation."""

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
from tools.diagnostics.verify_context_spatial import SOURCES

INTEGRATION = ROOT/'logs/context-spatial-v2-integration-20261205'
POOL = ROOT/'logs/dqn-ranked-pbt-20261205/training_opponents.json'
CONFIG = ROOT/'logs/dqn-onehot-pbt-20261205/champion130k_lr1e-05/round_150000/training/config.json'


def ranks(values):
    import numpy as np
    values=np.asarray(values); order=np.argsort(values,kind='stable'); result=np.empty(len(values),float)
    start=0
    while start<len(order):
        end=start+1
        while end<len(order) and values[order[end]]==values[order[start]]: end+=1
        result[order[start:end]]=(start+end-1)/2
        start=end
    return result


def prepare(args):
    import torch
    from rl.run_train import save_checkpoint,save_weights
    from tetris_ai.ranked_pbt import warm_start
    config=json.loads(CONFIG.read_text())
    if args.smoke: config.update(memory=16,warmup=2,batch_size=2,train_every=1,max_pieces=6)
    agent,env,candidates,config,opponent,state=warm_start(args.weights,config,json.loads(POOL.read_text()),107100,3e-6)
    args.output.mkdir(parents=True,exist_ok=False)
    save_checkpoint(args.output/'checkpoint_latest.pt',agent,env,candidates,config,opponent=opponent,training_state=state)
    save_weights(args.output/'model_step0.pth',agent.model)


def probe(args):
    import numpy as np
    import torch
    from tetris_ai.model import load_multiplayer_weights,build_model,checkpoint_model_config
    from tetris_ai.multiplayer import BattleMatch
    from tetris_ai import native_search
    torch.set_num_threads(2);native_search.set_backend('auto')
    source=load_multiplayer_weights(args.source,'cuda')
    panel=args.output/'behavior_panel.pt'
    if panel.exists(): panels=torch.load(panel,weights_only=False)
    else:
        panels=[]
        for i,profile in enumerate(('balanced','combo','pressure')):
            for recovery in (0.,1.):
                env=BattleMatch(profile,'balanced',107200+i,12,recovery_weight=1.,recovery_probability=recovery)
                for _ in range(4):
                    entries=list(env.get_next_states().items());states=[v[0] for _,v in entries]
                    panels.append(states)
                    action,(_,seq)=entries[int(np.argmax(source.batch_predict(states,'cuda')))]
                    _,done=env.step(action,seq,mode='realistic')
                    if done:break
        torch.save(panels,panel)
    ck=torch.load(args.output/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
    models=[]
    for key in ('online','target'):
        m=build_model(ck['format_version'],ck['architecture'],checkpoint_model_config(ck)).to('cuda').eval()
        m.load_state_dict(ck[key]);models.append(m)
    disagreements=[];correlations=[];margins=[];gaps=[];corrections=[]
    for states in panels:
        original=np.asarray(source.batch_predict(states,'cuda'))
        online,target=[np.asarray(m.batch_predict(states,'cuda')) for m in models]
        disagreements.append(int(original.argmax()!=online.argmax()))
        a,b=ranks(original),ranks(online)
        if a.std()>0 and b.std()>0: correlations.append(float(np.corrcoef(a,b)[0,1]))
        if len(online)>1:margins.append(float(np.sort(online)[-1]-np.sort(online)[-2]))
        gaps.extend(abs(online-target));corrections.extend(abs(online-original))
    previous=torch.load(args.previous,map_location='cpu',weights_only=True)['state_dict']
    delta=sum(float((v-previous[k]).double().square().sum()) for k,v in ck['online'].items() if v.is_floating_point())**.5
    if hasattr(models[0],'base'):
        for key,value in source.state_dict().items():
            torch.testing.assert_close(models[0].base.state_dict()[key].cpu(),value.cpu(),rtol=0,atol=0)
    count=len(ck['replay']['buffer'])
    result=dict(step=ck['step'],positions=len(panels),candidates=sum(map(len,panels)),
        action_disagreement=float(np.mean(disagreements)),mean_rank_correlation=float(np.mean(correlations)) if correlations else None,
        mean_top_two_margin=float(np.mean(margins)),mean_online_target_gap=float(np.mean(gaps)),
        mean_absolute_source_q_difference=float(np.mean(corrections)),parameter_change_l2=delta,
        replay_size=count,replay_age_range_placements=[0,max(0,count-1)],
        replay_age_note='Insertion ages of the rolling buffer, not ages sampled by PER.',
        panel_note='Fixed ordinary/recovery trajectories; no curated successful-setup labels.')
    write_json(args.output/f'probe_{ck["step"]}.json',result)


def supervise(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',supervisor_pid=os.getpid(),stages={},stage='preflight')
    write_json(out/'status.json',status)
    budget,interval=(12,6) if args.smoke else (5000,500)
    sources={k:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in SOURCES.items()}
    write_json(out/'protocol.json',dict(sources=sources,steps_per_arm=budget,probe_every=interval,
        training_seed=107100,selection_seed=107000 if args.smoke else 107010,confirmation_seeds_reserved=[108000,108001,108002],
        source_code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('rl/experiments/run_context_pilot.py','rl/run_train.py','tetris_ai/context_spatial.py','tetris_ai/model.py','tetris_ai/ranked_pbt.py')},
        frozen_pool=json.loads(POOL.read_text()),
        migrated_sha256={label:hashlib.sha256((INTEGRATION/label/'residual_onehot.pth').read_bytes()).hexdigest() for label in SOURCES},
        arms=['primary_10k_classic','primary_10k_residual','secondary_5k_classic','secondary_5k_residual'],
        settings='Matched fresh Adam/replay; LR3e-6; epsilon.05; existing ranked training configuration and frozen pool.',
        selection='33 games/checkpoint; seed107010; cap300; 0/2500/5000; all profiles, 3 heuristics,4 CNNs, swapped CNN seats.',
        scope='First gate only. No automatic promotion, PBT copying or subsequent architecture run. Confirmation reserved for review.',
        diagnostics='Fixed ordinary/recovery states every500 placements; tie-aware ranks; margins; Q drift; parameter change; replay insertion ages.',
        limitations='One training seed; no curated setup/cavity labels; full checkpoints only latest per arm; original sources protected.'))
    def run(name,command,folder):
        if shutil.disk_usage(out).free<1.5*2**30:raise OSError('Less than1.5GiB free: stopped before next stage; existing checkpoints preserved')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    try:
        for label,source in SOURCES.items():
            for kind in ('classic','residual'):
                arm=label+'_'+kind;folder=out/arm
                weights=source if kind=='classic' else INTEGRATION/label/'residual_onehot.pth'
                common=['-m','rl.experiments.run_context_pilot','--output',str(folder)]
                run(arm+'_prepare',common+['--prepare','--weights',str(weights)]+(['--smoke'] if args.smoke else []),out/'stages'/(arm+'_prepare'))
                previous=folder/'model_step0.pth'
                run(arm+'_probe0',common+['--probe','--source',str(source),'--previous',str(previous)],out/'stages'/(arm+'_probe0'))
                for step in range(interval,budget+1,interval):
                    run(arm+f'_train{step}',['rl/run_train.py','--resume',str(folder/'checkpoint_latest.pt'),
                        '--output',str(folder),'--steps',str(step),'--save-every',str(interval),
                        '--device','cuda','--threads','2','--search-backend','auto',
                        '--tensorboard-dir',str(out/'charts'/arm)],out/'stages'/(arm+f'_train{step}'))
                    run(arm+f'_probe{step}',common+['--probe','--source',str(source),'--previous',str(previous)],out/'stages'/(arm+f'_probe{step}'))
                    previous=folder/f'model_step{step}.pth'
                    status.update(completed_arm=arm,completed_placements=step);write_json(out/'status.json',status)
                # Evaluate preserved checkpoints after training, without changing training RNG.
                for step in (0,budget//2,budget):
                    evaluation=folder/f'evaluation_{step}'
                    run(arm+f'_eval{step}',['-m','rl.experiments.run_opponent_pilot','--panel-model',str(folder/f'model_step{step}.pth'),
                        '--panel-opponents',str(POOL),'--panel-seed','107000' if args.smoke else '107010','--panel-episodes','1',
                        '--panel-max-pieces','2' if args.smoke else '300','--output',str(evaluation/'results.json')],evaluation)
                    from evaluation.run_final_validation import metrics
                    games=json.loads((evaluation/'results.json').read_text())
                    if not games['complete'] or len(games['games'])!=33:raise RuntimeError('Incomplete evaluation panel')
                    summary_path=out/'summary.json';summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
                    result=metrics(games['games']);summary[arm+f'_{step}']=result;write_json(summary_path,summary)
                    from tetris_ai.logs import CustomTensorBoard
                    writer=CustomTensorBoard(str(out/'charts'/arm))
                    values=dict(wins=result['outcomes']['win'],losses=result['outcomes']['loss'],caps=result['outcomes']['capped'],
                                attack_per_piece=result['attack_per_piece'])
                    if result['win_rate'] is not None:values['win_rate']=result['win_rate']
                    writer.log(step,{'validation_selection':values});writer.close()
        for record in sources.values():
            if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:raise RuntimeError('Source hash changed')
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--smoke',action='store_true')
    p.add_argument('--prepare',action='store_true');p.add_argument('--probe',action='store_true')
    p.add_argument('--weights',type=Path);p.add_argument('--source',type=Path);p.add_argument('--previous',type=Path)
    args=p.parse_args()
    if args.prepare:prepare(args)
    elif args.probe:probe(args)
    else:supervise(args)
