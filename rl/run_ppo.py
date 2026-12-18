"""Fresh PPO training and exact rollout-boundary resumption. No DQN replay."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from tetris_ai import native_search
from tetris_ai.ppo import PPOModel,update
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.evaluation import evaluate_model,summarize,selection_score
from tetris_ai.logs import CustomTensorBoard


def save_weights(path,model):
    torch.save(dict(algorithm='ppo',format_version=4,architecture='ppo_classic',
        observation_mode='opponent_blind',recovery_weight=model.recovery_weight,state_dict=model.state_dict()),path)


def save_checkpoint(path,model,optimizer,env,step,config,best,last_eval):
    path=Path(path);temp=path.with_suffix('.tmp')
    torch.save(dict(algorithm='ppo',format_version=1,architecture='ppo_classic',
        model=model.state_dict(),optimizer=optimizer.state_dict(),env=env,step=step,
        config=config,best=best,last_eval=last_eval,python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),temp)
    temp.replace(path)


def train(args):
    branch_lr=getattr(args,'branch_learning_rate',None)
    if branch_lr is not None and (not args.resume or not math.isfinite(branch_lr) or branch_lr<=0):
        raise ValueError('--branch-learning-rate requires --resume and a positive finite rate')
    if min(args.steps,args.rollout,args.batch_size,args.epochs,args.threads,args.max_pieces)<=0:
        raise ValueError('Positive counts required')
    if not 0<args.learning_rate or not 0<args.clip<1 or args.target_kl<=0 or args.eval_every<0:
        raise ValueError('Invalid optimization settings')
    checkpoint=None
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False)
        if checkpoint.get('algorithm')!='ppo' or checkpoint.get('format_version')!=1:
            raise ValueError('Only trusted PPO full-state checkpoints can resume here')
        for key,value in checkpoint['config'].items():
            if key not in ('steps','output','resume','device','threads','search_backend','branch_learning_rate'):setattr(args,key,value)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'checkpoint_latest.pt').exists():raise ValueError('Use a new output directory')
    torch.set_num_threads(args.threads);native_search.set_backend(args.search_backend)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=PPOModel().to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate,eps=1e-5)
    env=BattleMatch('mixed','mixed',args.seed,args.max_pieces,vary=True,recovery_weight=1.,recovery_probability=.3)
    step=last_eval=0;best=None
    if checkpoint:
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        if branch_lr is not None:
            args.learning_rate=branch_lr
            for group in optimizer.param_groups:group['lr']=branch_lr
        env=checkpoint['env'];step=checkpoint['step'];best=checkpoint['best'];last_eval=checkpoint['last_eval']
        random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if args.device=='cuda' and checkpoint['cuda_rng'] is not None:torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        import shutil
        for filename in ('model_best.pth','checkpoint_best.pt','best_checkpoint.json'):
            source=Path(args.resume).parent/filename
            if source.exists() and source.resolve()!=(out/filename).resolve():shutil.copy2(source,out/filename)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    log=CustomTensorBoard(str(out));started=time.perf_counter();initial_step=step
    try:
        while step<args.steps:
            rollout=[];model.eval()
            for _ in range(min(args.rollout,args.steps-step)):
                entries=list(env.get_next_states().items());states=[v[0] for _,v in entries]
                with torch.no_grad():
                    dist,value=model.policy_value(states,args.device);action=dist.sample()
                    old_logp=dist.log_prob(action).item();old_value=value.item()
                index=int(action.item());placement,(_,sequence)=entries[index]
                reward,done=env.step(placement,sequence)
                rollout.append(dict(states=states,action=index,logp=old_logp,value=old_value,reward=reward,done=done))
                step+=1
                log.log(step,{'reward':env.last_reward_parts})
                if done:
                    log.log(step,{'episode':{k:v for k,v in env.metrics().items() if isinstance(v,(float,int))},
                                  'result':{k:int(env.outcome==k) for k in ('win','loss','capped')}})
                    env.reset()
            with torch.no_grad():
                bootstrap=0. if rollout[-1]['done'] else model.policy_value([v[0] for v in env.get_next_states().values()],args.device)[1].item()
            metrics=update(model,optimizer,rollout,bootstrap,args.device,args.epochs,args.batch_size,args.clip,args.target_kl)
            log.log(step,{'ppo':metrics,'performance':{'steps_per_second':(step-initial_step)/max(1e-6,time.perf_counter()-started)}})
            print(f'step={step} ppo={metrics}',flush=True)
            if args.eval_every and (step-last_eval>=args.eval_every or step==args.steps):
                # Evaluation cannot consume the training action-sampling RNG.
                state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),
                       torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
                try:
                    games=evaluate_model(model,episodes=5,seed=20000,max_pieces=300,profile='all',opponent='balanced',verbose=False)
                finally:
                    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
                    if state[3] is not None:torch.cuda.set_rng_state_all(state[3])
                summary=summarize(games);last_eval=step
                folder=out/'validation';folder.mkdir(exist_ok=True)
                (folder/f'step{step}.json').write_text(json.dumps(dict(step=step,summary=summary,games=games),indent=2))
                log.log(step,{'validation':{k:v for k,v in summary.items() if isinstance(v,(int,float))}})
                print(f'validation step={step} {summary}',flush=True)
                score=selection_score(summary)
                save_weights(out/f'model_step{step}.pth',model)
                if best is None or score>tuple(best):
                    best=score;save_weights(out/'model_best.pth',model)
                    save_checkpoint(out/'checkpoint_best.pt',model,optimizer,env,step,vars(args),best,last_eval)
                    (out/'best_checkpoint.json').write_text(json.dumps(dict(step=step,score=score),indent=2))
                save_checkpoint(out/'checkpoint_latest.pt',model,optimizer,env,step,vars(args),best,last_eval)
        save_weights(out/'model_final.pth',model)
        save_checkpoint(out/'checkpoint_latest.pt',model,optimizer,env,step,vars(args),best,last_eval)
    finally:log.close()
    return out


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--resume')
    p.add_argument('--branch-learning-rate',type=float,
                   help='Explicit resume-only learning-rate override; preserves Adam moments. Ordinary resume restores saved rate.')
    p.add_argument('--steps',type=int,default=100000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=1)
    p.add_argument('--rollout',type=int,default=512);p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--clip',type=float,default=.2);p.add_argument('--target-kl',type=float,default=.02)
    p.add_argument('--max-pieces',type=int,default=1000);p.add_argument('--eval-every',type=int,default=10000)
    p.add_argument('--search-backend',choices=['auto','python','native'],default='auto')
    return p


if __name__=='__main__':train(parser().parse_args())
