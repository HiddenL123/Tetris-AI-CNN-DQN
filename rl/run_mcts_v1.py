"""Bounded, opt-in V1 Double DQN with public-bag MCTS behavior."""
import argparse
from pathlib import Path
from rl.run_train import parser,train
from tetris_ai.collection_io import writer_lock


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',default='logs/v72-mcts-acquisition/lr_1e-05/model_update3000.pth')
    p.add_argument('--output',default='logs/mcts-dqn-v1')
    p.add_argument('--steps',type=int,default=50000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['auto','native','python'],default='native')
    p.add_argument('--engine',choices=['fast','reference'],default=None)
    p.add_argument('--fraction',type=float,default=.05)
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--roots',type=int,default=3)
    p.add_argument('--scenarios',type=int,default=1)
    p.add_argument('--simulations',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=256,help='MCTS neural candidate batch')
    p.add_argument('--opponent-probability',type=float,default=.7)
    p.add_argument('--save-every',type=int,default=5000)
    p.add_argument('--eval-every',type=int,default=5000)
    p.add_argument('--eval-cap',type=int,default=300)
    p.add_argument('--warmup',type=int,default=2000)
    p.add_argument('--memory',type=int,default=10000)
    p.add_argument('--train-batch',type=int,default=32)
    p.add_argument('--seed',type=int,default=76400)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not 0<a.fraction<=1 or not 0<=a.opponent_probability<=1 or not 1<=a.depth<=7 or min(a.roots,a.scenarios,a.simulations,a.batch_size,a.steps,a.save_every,a.warmup,a.memory,a.train_batch,a.eval_cap)<1 or a.eval_every<0:p.error('Invalid V1 budget')
    args=parser().parse_args([])
    args.steps=a.steps;args.seed=a.seed;args.device=a.device;args.threads=1;args.search_backend=a.backend;args.search_engine=a.engine
    args.output=a.output;args.memory=a.memory;args.warmup=a.warmup;args.batch_size=a.train_batch
    args.teacher_probability=0.;args.self_play_every=0;args.self_play_probability=0.
    args.vary_rules=True;args.save_every=a.save_every;args.eval_every=a.eval_every;args.eval_max_pieces=a.eval_cap
    args.eval_seed=76500;args.save_best_checkpoint=bool(a.eval_every)
    args.mcts_policy=dict(fraction=a.fraction,depth=a.depth,roots=a.roots,scenarios=a.scenarios,
        simulations=a.simulations,batch_size=a.batch_size,opponent_probability=a.opponent_probability)
    if a.resume:
        args.resume=str(Path(a.output)/'checkpoint_latest.pt')
        if not Path(args.resume).is_file():p.error('No checkpoint to resume')
    else:
        args.init_weights=a.weights;args.init_epsilon=.05;args.learning_rate=1e-6
        if not Path(a.weights).is_file():p.error('Missing source weights')
    print('V1_PLAN',vars(args),flush=True)
    if a.execute:
        with writer_lock(Path(a.output).with_name(Path(a.output).name+'.writer.lock')):
            train(args)


if __name__=='__main__':main()
