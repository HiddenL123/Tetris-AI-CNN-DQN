"""PPO first: wait for the existing experiment, train classic CNN, then evaluate."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
import sys
import time
from pathlib import Path
from rl.experiments.run_opponent_pilot import ROOT,REPERTOIRE,run_stage,write_json,panel


def main(output,dependency,start_now=False):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'experiment.json').exists():
        previous=json.loads((output/'status.json').read_text())
        if not start_now or previous.get('stage')!='released_by_user' or previous.get('stages'):
            raise ValueError('Experiment already exists')
    write_json(output/'experiment.json',dict(algorithm='ppo',architecture='classic CNN with policy and pooled-state value head',
        dependency=str(dependency),start_now=start_now,steps=100000,seed=42,observation='v4 transport, opponent summaries masked',
        initialization='fresh; no old replay/optimizer/weights',rollout=512,epochs=4,minibatch_states=8,
        learning_rate=1e-4,clip=.2,target_kl=.02,entropy_coef=.01,value_coef=.5,gamma=.99,gae_lambda=.95,
        controls='Mixed rules/heuristics, original recovery probability.3 and2-4 legal rows, original reward/shaping. '
                 'No teacher, epsilon, replay, target network, self-play, tree search, piece encoding change or curriculum.',
        validation='Every ~10k placements at completed rollout boundaries, final exact100k;15 cases seeds20000-20004, cap300.',
        confirmation='99 cases per arm, seeds85000-85002, cap500: masked V4, PPO final and distinct best.',
        caveat='Pilot implementation/run; PPO does not guarantee stability. Algorithm and on-policy data collection differ from DQN.'))
    status=dict(status='waiting',stage='wait_for_recovery',supervisor_pid=os.getpid(),stages={})
    write_json(output/'status.json',status)
    try:
        started=time.monotonic()
        while not start_now:
            state=json.loads(dependency.read_text())
            if state['status']=='complete':break
            if state['status']=='failed':raise RuntimeError('Existing experiment failed; PPO queue stopped')
            if time.monotonic()-started>48*3600:raise TimeoutError('Dependency wait exceeded48h')
            time.sleep(30)
        status['status']='running'
        folder=output/'training'
        run_stage(output,status,'train_ppo',[sys.executable,'-u',str(ROOT/'rl/run_ppo.py'),
            '--output',str(folder),'--steps','100000','--device','cuda','--threads','4',
            '--search-backend','native'],folder)
        targets=[('v4_blind',REPERTOIRE/'v4_final.pth'),('ppo_final',folder/'model_final.pth')]
        if json.loads((folder/'best_checkpoint.json').read_text())['step']!=100000:
            targets.append(('ppo_best',folder/'model_best.pth'))
        for name,path in targets:
            destination=output/'evaluation'/name
            command=[sys.executable,'-u','-m','rl.experiments.run_ppo_experiment','--panel',str(path),'--output',str(destination/'results.json')]
            if name=='v4_blind':command.append('--blind-baseline')
            run_stage(output,status,'evaluate_'+name,command,destination)
        status.update(status='complete',stage='complete',child_pid=None);write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=repr(error));write_json(output/'status.json',status)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--after',type=Path,default=ROOT/'logs/recovery-long-20261203/status.json')
    p.add_argument('--panel',type=Path);p.add_argument('--blind-baseline',action='store_true')
    p.add_argument('--start-now',action='store_true',help='Explicitly bypass the dependency wait; existing released queue only')
    args=p.parse_args()
    if args.panel:
        from tetris_ai.model import load_multiplayer_weights
        from tetris_ai.bag_search import blind_states
        model=load_multiplayer_weights(args.panel,'cuda')
        if args.blind_baseline:
            predict=model.batch_predict
            model.batch_predict=lambda states,device:predict(blind_states(states),device)
        panel(str(args.panel),args.output,seed_start=85000,learner=model)
    else:main(args.output.resolve(),args.after.resolve(),args.start_now)
