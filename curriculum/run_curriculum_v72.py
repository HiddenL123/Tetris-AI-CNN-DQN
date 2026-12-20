"""V7.2: V7.1 construction supervision plus public seven-bag MCTS preferences."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from curriculum import run_curriculum_v6 as bank
from curriculum import run_curriculum_v71 as v71
from curriculum.guided import compact
from tetris_ai.bag_search import PublicBagTracker, blind_states
from tetris_ai.mcts_search import choose
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.collection_io import writer_lock


class SearchTrainer(v71.TrajectoryTrainer):
    def __init__(self,a,data,controls,parent):
        super().__init__(a,data,controls,parent)
        self.match=None;self.tracker=None;self.episode=0

    def state(self):
        return dict(super().state(),match=self.match,tracker=self.tracker,episode=self.episode)

    def restore(self,s):
        super().restore(s)
        self.match=s['match'];self.tracker=s['tracker'];self.episode=s['episode']

    @torch.no_grad()
    def example(self,model):
        a=self.a
        if self.rng.random()>=a.search_fraction:return super().example(model)
        model.eval()
        if self.match is None or self.match.outcome:
            # Bounded on-policy training, not a new bank or an evaluation root.
            self.match=BattleMatch('mixed','mixed',a.game_seed+self.episode,a.game_cap,
                recovery_weight=model.recovery_weight,observation_version=model.observation_version)
            self.episode+=1
            self.tracker=PublicBagTracker(self.match.player.current_piece,self.match.player.queue)
            self.counts['mcts_episodes']+=1
        env=self.match;board=env.player
        entries=list(env.get_next_states().items())
        index,info=choose(board,entries,model,self.tracker,a.device,depth=a.search_depth,
            root_width=a.root_width,scenarios=a.scenarios,simulations=a.simulations,
            exploration=a.exploration,temperature=a.temperature,seed=a.game_seed+self.episode*10000+env.pieces*100)
        self.counts['mcts_draws']+=1
        self.counts['mcts_expanded']+=info['expanded']
        self.counts['mcts_rollouts']+=info['completed_rollouts']
        self.counts['mcts_changed']+=int(index!=info['baseline'])
        pairs=[]
        if info['scores']:
            roots=info['roots'];scores=np.asarray(info['scores'])
            best=int(scores.argmax())
            # Only root decisions with matched scenario/rollout evidence.
            # Do not train on sampled future actions as if they were observed.
            worse=[j for j in range(len(roots)) if scores[best]-scores[j]>=a.score_gap]
            worse.sort(key=lambda j:(roots[j]!=info['baseline'],-scores[j]))
            named=any(r['tsd'] and r['survived'] for r in info['root_details'][best]['scenario_best'])
            self.counts['mcts_selected_sampled_tsd']+=int(named)
            for j in worse[:a.max_search_pairs]:
                gain=float(scores[best]-scores[j])
                margin=a.margin*max(.25,min(1.,gain/.2))
                pairs.append(dict(parts=compact(blind_states([entries[roots[best]][1][0],entries[roots[j]][1][0]])),
                    margin=margin,gain=gain,family='natural',weight=2. if named else 1.,
                    priority=v71.priority(margin,gain),kind='search',corrected=roots[j]==info['baseline'],named=named))
        self.counts['mcts_pairs']+=len(pairs);self.counts['pairs']+=len(pairs)
        self.counts['natural_pairs']+=len(pairs)
        self.counts['chosen_corrected']+=sum(p['corrected'] for p in pairs)
        # Execute one legal move in the actual battle, observe newly revealed
        # pieces/garbage, then replan at the next MCTS draw.
        action,(_,seq)=entries[index]
        draws=1+int(action[2] and board.held_piece==-1)
        before=board.generated
        env.step(action,seq,mode='realistic')
        self.counts['mcts_actual_generated']+=board.generated-before
        self.counts['mcts_actual_tsd']+=int(board.last_lines==2 and board.last_spin=='T Full')
        if not env.outcome:self.tracker.advance(board.queue,draws)
        return pairs

    def report(self,model,step):
        r=super().report(model,step)
        r['control_agreement_reference']='V7.1 1e-5 update3000 starting policy'
        return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('datasets/opens-20261217'))
    p.add_argument('--controls',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--weights',type=Path,default=Path('logs/v71-trajectory-rate/lr_1e-05/model_update3000.pth'))
    p.add_argument('--output',type=Path,default=Path('logs/v72-mcts-acquisition'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['native','auto','python'],default='native')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=75103)
    p.add_argument('--game-seed',type=int,default=76200)
    p.add_argument('--game-cap',type=int,default=80)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--report-every',type=int,default=250)
    p.add_argument('--rate',type=float,choices=[3e-6,1e-5],default=1e-5)
    p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--anchor-count',type=int,default=256)
    p.add_argument('--calibration',type=int,default=20)
    p.add_argument('--eval-n',type=int,default=100)
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--app-tolerance',type=float,default=.05)
    p.add_argument('--natural-horizon',type=int,default=4)
    p.add_argument('--rollin',type=int,default=3)
    p.add_argument('--beam',type=int,default=3)
    p.add_argument('--width',type=int,default=4)
    p.add_argument('--replay-size',type=int,default=2048)
    p.add_argument('--replay-batch',type=int,default=4)
    p.add_argument('--replay-fraction',type=float,default=.25)
    p.add_argument('--search-fraction',type=float,default=.35)
    p.add_argument('--search-depth',type=int,default=7)
    p.add_argument('--root-width',type=int,default=4)
    p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--simulations',type=int,default=4)
    p.add_argument('--exploration',type=float,default=.8)
    p.add_argument('--temperature',type=float,default=.15)
    p.add_argument('--score-gap',type=float,default=.05)
    p.add_argument('--max-search-pairs',type=int,default=2)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.updates,a.report_every,a.threads,a.anchor_count,a.calibration,a.eval_n,a.beam,a.width,a.natural_horizon,a.replay_size,a.replay_batch,a.game_cap,a.root_width,a.scenarios,a.simulations,a.max_search_pairs)<1:p.error('Counts must be positive')
    if not 0<a.threshold<=1 or not 0<=a.app_tolerance or not a.margin>0 or a.rollin<0 or a.natural_horizon>6 or not 0<a.replay_fraction<1 or not 0<a.search_fraction<=1 or not 1<=a.search_depth<=14 or not a.score_gap>0 or not math.isfinite(a.exploration) or a.exploration<0 or not math.isfinite(a.temperature) or a.temperature<=0:p.error('Invalid settings')
    a.rates=[a.rate]
    data=bank.Bank(a.bank,8);controls=bank.Bank(a.controls,8)
    if bank.read_json(a.bank/'complete.json')['signature']!=data.signature():raise ValueError('Incomplete tactical bank')
    settings=dict(version=2,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('execute','resume')},
                  bank=data.signature(),controls=controls.signature(),weights=bank.digest(a.weights))
    print('V72_PLAN',settings,flush=True)
    if not a.execute:return
    with writer_lock(a.output.with_name(a.output.name+'.writer.lock')):
        a.output.mkdir(parents=True,exist_ok=True);plan=a.output/'plan.json'
        if plan.exists():
            if not a.resume:raise FileExistsError(plan)
            settings=v71.resume_plan(bank.read_json(plan),settings)
        else:
            if a.resume or any(a.output.iterdir()):raise ValueError('No matching run')
            bank.atomic_json(plan,settings)
        if bank.digest(a.weights)!=settings['weights'] or data.signature()!=settings['bank'] or controls.signature()!=settings['controls']:raise ValueError('Inputs changed')
        history=v71.run_arm(a,data,controls,a.rate,settings,trainer_factory=SearchTrainer)
        bank.atomic_json(a.output/'comparison.json',{str(a.rate):history})
        print('V72_COMPLETE',a.output/'comparison.json',flush=True)


if __name__=='__main__':main()
