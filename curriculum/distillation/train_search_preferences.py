"""Learn explicit search-preferred action rankings from saved teacher examples."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import random
from pathlib import Path
import numpy as np
import torch
from rl.run_train import save_weights
from curriculum.distillation.run_search_experiments import tensorize
from rl.experiments.run_opponent_pilot import ROOT,REPERTOIRE,run_stage,write_json
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.logs import CustomTensorBoard
import sys


def preference_loss(q, scores, original, gap=.1, margin=.05):
    best=int(np.argmax(scores))
    worse=np.flatnonzero(np.asarray(scores)[best]-np.asarray(scores)>=gap)
    if not len(worse):raise ValueError('No clear preference in this example')
    # A margin stops pushing once the required ordering is achieved. Only the
    # common value offset is weakly anchored; old rankings are not targets.
    ranking=torch.relu(margin-q[best]+q[torch.as_tensor(worse,device=q.device)]).mean()
    return ranking+.01*(q.mean()-float(np.mean(original))).square()


def measure(model,rows,device):
    top=[];changed=[];clear=[]
    for r in rows:
        q=np.asarray(model.batch_predict(r['states'],device))
        scores=np.asarray(r['scores']);teacher=int(scores.argmax());base=int(np.argmax(r['baseline_q']))
        top.append(int(q.argmax()==teacher))
        bad=np.flatnonzero(scores[teacher]-scores>=.1)
        if len(bad):clear.extend((q[teacher]>q[bad]).tolist())
        if scores[teacher]-scores[base]>=.1:changed.append(bool(q[teacher]>q[base]))
    return dict(top_agreement=float(np.mean(top)),clear_pair_accuracy=float(np.mean(clear)),
                changed_choice_accuracy=float(np.mean(changed)) if changed else 0.,
                changed_cases=len(changed),positions=len(rows))


def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise ValueError('Output already exists')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.manual_seed(75042);rng=random.Random(75042)
    dataset=ROOT/'logs/search-guided-20261202/teacher_examples.pt'
    rows=torch.load(dataset,map_location='cpu',weights_only=False)
    held=[r for r in rows if r['episode']%5==4]
    train=[r for r in rows if r['episode']%5!=4 and np.ptp(r['scores'])>=.1]
    if not train or not held:raise ValueError('Missing train or held-out examples')
    write_json(out/'protocol.json',dict(dataset=str(dataset),train_positions=len(train),held_positions=len(held),
        updates=args.updates,batch_positions=16,learning_rate=1e-5,score_gap=.1,ranking_margin=.05,
        loss='Hinge teacher-best versus alternatives with rollout gap >= .1; .01 common-Q-offset anchor; no per-action old-Q anchor',
        split='Same episode-level split as prior experiment; held-out examples are now development/selection data',
        gate='Selected checkpoint must improve top agreement by >= .02 and search-changed pair accuracy by >= .10 over V4',
        confirmation_seeds=[75000,75001,75002],note='Search preferences are approximate labels, not proven optimal moves. No RL continuation.'))
    status=dict(status='running',stage='training',stages={})
    log=CustomTensorBoard(str(out/'training'))
    try:
        model=load_multiplayer_weights(REPERTOIRE/'v4_final.pth',args.device)
        model.optimizer=torch.optim.Adam(model.parameters(),lr=1e-5)
        baseline=measure(model,held,args.device)
        records=[dict(update=0,metrics=baseline)];best=None;best_update=None
        write_json(out/'learning.json',records)
        print('baseline',baseline,flush=True)
        for update in range(1,args.updates+1):
            batch=rng.choices(train,k=16)
            states=[s for r in batch for s in r['states']]
            prediction=model(*tensorize(states,args.device)).flatten()
            offset=0;terms=[]
            for row in batch:
                n=len(row['states'])
                terms.append(preference_loss(prediction[offset:offset+n],row['scores'],row['baseline_q']))
                offset+=n
            loss=torch.stack(terms).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite preference loss')
            model.optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);model.optimizer.step()
            if update%100==0 or update==args.updates:
                status.update(stage='training',updates=update,total=args.updates,loss=loss.item())
                write_json(out/'status.json',status);log.log(update,{'preference':{'loss':loss.item()}})
                print('update',update,'loss',loss.item(),flush=True)
            if update%500==0 or update==args.updates:
                metrics=measure(model,held,args.device)
                records.append(dict(update=update,metrics=metrics));write_json(out/'learning.json',records)
                log.log(update,{'heldout':metrics});save_weights(out/f'model_update{update}.pth',model)
                score=(metrics['top_agreement'],metrics['changed_choice_accuracy'])
                if best is None or score>best:
                    best=score;best_update=update;save_weights(out/'model_best.pth',model)
                print('heldout',update,metrics,flush=True)
        save_weights(out/'model_final.pth',model)
        torch.save(dict(model=model.state_dict(),optimizer=model.optimizer.state_dict(),updates=args.updates,
                        sampler_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None),out/'supervised_state.pt')
        passed=best[0]>=baseline['top_agreement']+.02 and best[1]>=baseline['changed_choice_accuracy']+.10
        write_json(out/'selection.json',dict(best_update=best_update,baseline=baseline,
            best_top_agreement=best[0],best_changed_choice_accuracy=best[1],imitation_gate_passed=passed))
        log.close()
        del model,prediction,loss,terms
        gc.collect()
        if args.device=='cuda':torch.cuda.empty_cache()
        if not passed or args.skip_panel:
            status.update(status='complete',stage='complete',panel_skipped=True,reason='smoke configuration' if args.skip_panel else 'Held-out imitation gate not met')
            write_json(out/'status.json',status);return
        for name,path in [('original_v4',REPERTOIRE/'v4_final.pth'),('previous_distilled',ROOT/'logs/search-guided-20261202/distilled/model_final.pth'),('preference_student',out/'model_best.pth')]:
            folder=out/'evaluation'/name
            run_stage(out,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(path),'--panel-seed','75000','--output',str(folder/'results.json')],folder)
        status.update(status='complete',stage='complete',child_pid=None);write_json(out/'status.json',status)
    except BaseException as error:
        status.update(status='failed',stage='failed',error=str(error));write_json(out/'status.json',status);raise
    finally:log.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=2000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--skip-panel',action='store_true')
    args=p.parse_args()
    if args.updates<1:p.error('Updates must be positive')
    run(args)
