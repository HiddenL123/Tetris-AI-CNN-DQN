"""Two bounded experiments: search distillation, then distillation plus RL."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import gc
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from rl.run_train import save_weights
from rl.experiments.run_opponent_pilot import ROOT,SOURCE,REPERTOIRE,run_stage,write_json
from tetris_ai import native_search
from tetris_ai.evaluation import evaluate_model,summarize,selection_score
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.search_teacher import choose
from tetris_ai.logs import CustomTensorBoard


def tensorize(states,device):
    return (torch.as_tensor(np.asarray([s[0] for s in states]),dtype=torch.float32,device=device).unsqueeze(1),
            torch.as_tensor(np.asarray([s[1] for s in states]),dtype=torch.float32,device=device),
            torch.as_tensor(np.asarray([s[2] for s in states]),dtype=torch.float32,device=device))


def main(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise ValueError('Output already used')
    torch.set_num_threads(4);native_search.set_backend('native')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    random.seed(73042);np.random.seed(73042);torch.manual_seed(73042)
    status=dict(status='running',stage='teacher_pilot',supervisor_pid=os.getpid(),stages={})
    def progress(stage,**extra):
        status.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**extra)
        write_json(out/'status.json',status)
    teacher=load_multiplayer_weights(REPERTOIRE/'v4_final.pth','cuda').requires_grad_(False)
    write_json(out/'protocol.json',dict(experiments=['search_distillation','search_distillation_then_RL'],
        source=str(SOURCE),depth=3,width=6,garbage_scenarios=2,positions=args.positions,
        collection_minutes=args.collection_minutes,supervised_updates=args.updates,
        supervised_lr=1e-5,supervised_loss='KL at temperature .2 to rollout score distribution plus MSE anchor to V4 candidate Q',
        rl_placements=args.rl_steps,rl_lr=1e-5,retention_fraction=.2,frozen_opponents=.25,
        train_seeds_start=70000,pilot_seed=71000,confirmation_seeds=[72000,72001,72002],
        limits='Local own-board rollout; no future opponent attacks; public preview only; hidden root rows zeroed; independent garbage samples. No named tactics supervision.',
        transition='Supervised phase resets Adam; RL keeps supervised Adam and explicitly synchronizes target to student. Original replay retained, with 20% source retention during RL.'))
    try:
        progress('teacher_pilot')
        pilot=[]
        for profile in ('balanced','combo','pressure'):
            for policy in ('v4','teacher'):
                env=BattleMatch(profile,'balanced',71000,args.pilot_cap,recovery_weight=1.)
                changes=0;started=time.monotonic()
                while env.outcome is None:
                    entries=list(env.get_next_states().items())
                    if policy=='teacher':
                        index,info=choose(env.player,entries,teacher)
                        changes+=int(index!=info['baseline'])
                    else:index=int(np.argmax(teacher.batch_predict([v[0] for _,v in entries],'cuda')))
                    action,(_,seq)=entries[index];env.step(action,seq,mode='realistic')
                pilot.append(dict(policy=policy,changes=changes,seconds=time.monotonic()-started,**env.metrics()))
                write_json(out/'teacher_pilot.json',pilot)
                print('pilot',policy,profile,env.metrics(),flush=True)
        # A small pilot is a stop signal for obvious harm, not proof of strength.
        a=[g for g in pilot if g['policy']=='v4'];b=[g for g in pilot if g['policy']=='teacher']
        if all(g['outcome']=='loss' for g in b) and sum(g['pieces'] for g in b)<.6*sum(g['pieces'] for g in a):
            progress('teacher_rejected',status='complete',reason='Teacher lost all pilot games and survived under 60% of baseline placements; no long training launched')
            return
        progress('collecting')
        rows=[];episode=0;started=time.monotonic()
        while len(rows)<args.positions and time.monotonic()-started<args.collection_minutes*60:
            env=BattleMatch('mixed','mixed',70000+episode,300,recovery_weight=1.,recovery_probability=.3,vary=True)
            while env.outcome is None and len(rows)<args.positions:
                entries=list(env.get_next_states().items())
                base=int(np.argmax(teacher.batch_predict([v[0] for _,v in entries],'cuda')))
                if env.pieces%4==0:
                    index,info=choose(env.player,entries,teacher)
                    rows.append(dict(episode=episode,states=[entries[i][1][0] for i in info['indices']],
                                     scores=info['scores'],baseline_q=info['baseline_q'],changed=index!=base))
                    # Mix teacher-driven and V4-driven trajectories for coverage.
                    if episode%2:base=index
                action,(_,seq)=entries[base];env.step(action,seq)
                if len(rows)%50==0:progress('collecting',positions=len(rows),episodes=episode+1)
                if time.monotonic()-started>=args.collection_minutes*60:break
            episode+=1
        if len(rows)<32:raise RuntimeError('Insufficient teacher examples')
        torch.save(rows,out/'teacher_examples.pt')
        write_json(out/'dataset.json',dict(positions=len(rows),episodes=episode,changed=sum(r['changed'] for r in rows)))
        student=load_multiplayer_weights(REPERTOIRE/'v4_final.pth','cuda')
        student.optimizer=torch.optim.Adam(student.parameters(),lr=1e-5)
        train=[r for r in rows if r['episode']%5!=4]
        held=[r for r in rows if r['episode']%5==4]
        rng=random.Random(73042);history=[]
        learning_log=CustomTensorBoard(str(out/'distilled'))
        progress('distillation',updates=0)
        for update in range(1,args.updates+1):
            batch=rng.choices(train,k=16);states=[s for r in batch for s in r['states']]
            prediction=student(*tensorize(states,'cuda')).flatten();offset=0;losses=[]
            for row in batch:
                n=len(row['states']);q=prediction[offset:offset+n];offset+=n
                target=torch.softmax(torch.tensor(row['scores'],device='cuda')/.2,dim=0)
                anchor=torch.tensor(row['baseline_q'],device='cuda')
                losses.append(torch.nn.functional.kl_div(torch.log_softmax(q/.2,dim=0),target,reduction='sum')*.04+
                              torch.nn.functional.mse_loss(q,anchor))
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite distillation loss')
            student.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1.);student.optimizer.step()
            if update%100==0 or update==args.updates:
                learning_log.log(update,{'distillation':{'loss':loss.item()}})
                progress('distillation',updates=update,loss=loss.item())
                print('distillation',update,'loss',loss.item(),flush=True)
            if update in {args.updates//2,args.updates}:
                games=evaluate_model(student,episodes=5,seed=20000,max_pieces=300,profile='all',opponent='balanced',verbose=False)
                history.append(dict(update=update,summary=summarize(games),games=games))
                learning_log.log(update,{'validation':history[-1]['summary']})
                write_json(out/'distillation_validation.json',history)
                save_weights(out/f'distilled_update{update}.pth',student)
        learning_log.close()
        if held:
            agreement=[]
            for row in held:
                q=student.batch_predict(row['states'],'cuda');agreement.append(int(np.argmax(q)==np.argmax(row['scores'])))
            write_json(out/'heldout_teacher_agreement.json',dict(positions=len(held),agreement=float(np.mean(agreement))))
        distilled=out/'distilled';distilled.mkdir(exist_ok=True)
        save_weights(distilled/'model_final.pth',student);save_weights(distilled/'model_best.pth',student)
        progress('prepare_RL')
        source=torch.load(SOURCE,map_location='cpu',weights_only=False)
        source['online']={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
        source['target']=copy.deepcopy(source['online']);source['optimizer']=student.optimizer.state_dict()
        summary=history[-1]['summary'];state=source['training_state']
        state.update(best_validation_score=selection_score(summary),best_validation_step=source['step'],last_validation_step=source['step'])
        state.pop('best_checkpoint_step',None)
        source['config']['save_best_checkpoint']=False
        source['config']['eval_every']=2500
        source['config']['learning_rates']=[1e-5]
        source['training_state']['search_distillation']=dict(updates=args.updates,positions=len(rows),target_synchronized=True,optimizer_reset_for_supervised_phase=True)
        torch.save(source,distilled/'checkpoint_latest.pt')
        del source,student,rows,train,held,teacher,loss,losses,prediction,q,target,anchor,batch,states
        gc.collect()
        torch.cuda.empty_cache()
        branch=out/'rl_branch.json'
        write_json(branch,dict(probability=.25,seed=61042,models=[str(REPERTOIRE/f'{name}.pth') for name in ('v4_75k','v4_final','v5_75k')],
                              replay_retention_fraction=.2,learning_rate=1e-5,eval_every=2500,save_best_checkpoint=True))
        run_stage(out,status,'train_distilled_RL',[sys.executable,'-u',str(ROOT/'rl/run_train.py'),'--resume',str(distilled/'checkpoint_latest.pt'),
            '--output',str(out/'distilled_RL'),'--steps',str(100000+args.rl_steps),'--device','cuda','--threads','4',
            '--search-backend','native','--save-every','2500','--branch-config',str(branch)],out/'distilled_RL')
        for name,path in [('original_v4',REPERTOIRE/'v4_final.pth'),('distilled',distilled/'model_final.pth'),('distilled_RL',out/'distilled_RL/model_final.pth')]:
            folder=out/'evaluation'/name
            run_stage(out,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot','--panel-model',str(path),
                '--panel-seed','72000','--output',str(folder/'results.json')],folder)
        progress('complete',status='complete',child_pid=None)
    except BaseException as error:
        progress('failed',status='failed',error=str(error));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--positions',type=int,default=2400)
    p.add_argument('--collection-minutes',type=float,default=45)
    p.add_argument('--updates',type=int,default=2000)
    p.add_argument('--rl-steps',type=int,default=5000)
    p.add_argument('--pilot-cap',type=int,default=150)
    args=p.parse_args()
    if min(args.positions,args.collection_minutes,args.updates,args.rl_steps,args.pilot_cap)<=0:p.error('Budgets must be positive')
    main(args)
