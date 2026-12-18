"""Convert the three retained DQN PBT candidates and audit shared gameplay traces."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import gc
import json
import os
from pathlib import Path
import torch
import numpy as np
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch
from tetris_ai import native_search
from tetris_ai.onehot_surgery import convert_full,convert_weight_file
from rl.experiments.run_opponent_pilot import ROOT,write_json

SOURCES={
    'seed2_140k':ROOT/'logs/dqn-pbt-20261204/lr1e-05_seed2/round_140000/training/checkpoint_latest.pt',
    'seed1_140k':ROOT/'logs/dqn-pbt-20261204/lr1e-05_seed1/round_140000/training/checkpoint_latest.pt',
    'champion130k':ROOT/'logs/dqn-pbt-20261204/champion/checkpoint_latest.pt',
}


def audit(old,new,old_target,new_target,device,cap):
    records=[];max_error=0.;target_error=0.;disagreements=0;max_regret=0.;candidates=0;positions=0
    for profile in ['balanced','combo','pressure']:
        env=BattleMatch(profile,'balanced',95000,cap,recovery_weight=1.,observation_version=4)
        while env.outcome is None:
            entries=list(env.get_next_states().items());states=[v[0] for _,v in entries]
            before=np.asarray(old.batch_predict(states,device));after=np.asarray(new.batch_predict(states,device))
            np.testing.assert_allclose(before,after,rtol=2e-5,atol=2e-5)
            max_error=max(max_error,float(np.max(np.abs(before-after))))
            a=int(before.argmax());b=int(after.argmax());disagreements+=int(a!=b)
            max_regret=max(max_regret,float(before[a]-before[b]))
            if env.pieces<8:
                t0=np.asarray(old_target.batch_predict(states,device));t1=np.asarray(new_target.batch_predict(states,device))
                np.testing.assert_allclose(t0,t1,rtol=2e-5,atol=2e-5)
                target_error=max(target_error,float(np.max(np.abs(t0-t1))))
            candidates+=len(states);positions+=1
            placement,(_,seq)=entries[a];env.step(placement,seq,mode='realistic')
        records.append(env.metrics())
    if max_regret>1e-4:raise RuntimeError('Surgery changed a non-tied action choice')
    return dict(positions=positions,candidates=candidates,online_max_abs_error=max_error,
        target_max_abs_error=target_error,action_disagreements=disagreements,max_old_q_regret=max_regret,
        traces=records,interpretation='Shared original-policy traces, three rules, seed95000; numerical equivalence audit, not a strength test.')


def main(out,device,cap):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);native_search.set_backend('auto')
    status=dict(status='running',pid=os.getpid(),models={});write_json(out/'status.json',status)
    try:
        for name,path in SOURCES.items():
            status['stage']=name;write_json(out/'status.json',status)
            source=torch.load(path,map_location='cpu',weights_only=False)
            converted=convert_full(source)
            models=[]
            for state,arch in [(source['online'],'classic'),(converted['online'],'classic_onehot'),
                               (source['target'],'classic'),(converted['target'],'classic_onehot')]:
                model=MultiplayerCNN(4,arch).to(device).eval();model.load_state_dict(state);models.append(model)
            report=audit(*models,device,cap)
            dest=out/name;dest.mkdir()
            temp=dest/'checkpoint_latest.pt.tmp';torch.save(converted,temp);temp.replace(dest/'checkpoint_latest.pt')
            torch.save(dict(format_version=4,architecture='classic_onehot',recovery_weight=source['config']['recovery_weight'],
                            state_dict=converted['online']),dest/'model.pth')
            best=path.parent/'model_best.pth'
            if best.exists():torch.save(convert_weight_file(torch.load(best,map_location='cpu',weights_only=True)),dest/'model_best.pth')
            report.update(source=str(path),step=source['step'],architecture='classic_onehot',
                          optimizer_reset=converted['surgery']['optimizer_reset'])
            write_json(dest/'conversion.json',report);status['models'][name]=report;write_json(out/'status.json',status)
            print(name,json.dumps({k:v for k,v in report.items() if k!='traces'}),flush=True)
            del source,converted,models,model;gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
        status.update(status='complete',stage='complete')
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--cap',type=int,default=150)
    a=p.parse_args();main(a.output.resolve(),a.device,a.cap)
