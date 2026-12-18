"""Clone a trained combined CNN and prepare physically smaller, calibrated variants."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.structured_pruning import ActivationImportance, compact


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scores(model, states):
    values=[]
    with torch.inference_mode():
        for start in range(0,len(states),128):
            batch=states[start:start+128]
            b,s,a=[torch.as_tensor(np.asarray([x[i] for x in batch]),dtype=torch.float32) for i in range(3)]
            values.extend(model(b.unsqueeze(1),s,a).flatten().tolist())
    return np.asarray(values)


def collect(model,seed):
    panels=[];records=[]
    for i,profile in enumerate(('balanced','combo','pressure')):
        for recovery in (0.,1.):
            env=BattleMatch(profile,'balanced',seed=seed+i,max_pieces=12,
                recovery_weight=model.recovery_weight,recovery_probability=recovery,
                observation_version=model.observation_version)
            for step in range(6):
                entries=list(env.get_next_states().items())
                if not entries:break
                states=[v[0] for _,v in entries];panels.append(states)
                records.append(dict(profile=profile,recovery=recovery,seed=seed+i,step=step,candidates=len(states)))
                action,(_,seq)=entries[int(scores(model,states).argmax())]
                _,done=env.step(action,seq,mode='realistic')
                if done:break
    return panels,records


def main(args):
    from rl.experiments.run_context_pilot import ranks,POOL,CONFIG
    torch.set_num_threads(1);torch.manual_seed(116000)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=args.source.resolve();source_hash=digest(source)
    model=load_multiplayer_weights(source,'cpu')
    if model.architecture!='champion_residual_v2':raise ValueError('Expected trained champion residual source')
    calibration,calibration_meta=collect(model,116000)
    validation,validation_meta=collect(model,116100)
    with ActivationImportance(model) as importance:
        for states in calibration:scores(model,states)
    weights=importance.scores()
    reference=[scores(model,states) for states in validation]
    torch.save(dict(calibration=calibration,validation=validation),out/'positions.pt')
    report=dict(source=str(source),source_sha256=source_hash,architecture='combined_pruned_v1',
        calibration=calibration_meta,validation=validation_meta,variants={},
        importance='Mean absolute post-activation times downstream L1 weight; all candidate placements weighted equally.',
        training='Both branches trainable in every variant, including unpruned control. Fresh Adam/replay and target=online.',
        limitations='Q drift is not a playing-strength estimate. CPU correctness only; GPU timing and gameplay pending.',
        code_sha256={p:digest(p) for p in ('tetris_ai/pruned_combined.py','tetris_ai/structured_pruning.py','rl/experiments/prepare_pruning_pilot.py')})
    for label,ratio in [('control',0.),('prune10',.1),('prune25',.25),('prune40',.4)]:
        candidate,record=compact(model,ratio,weights);differences=[];agreements=[];regrets=[];correlations=[]
        for states,original in zip(validation,reference):
            current=scores(candidate,states)
            if not ratio:np.testing.assert_array_equal(current,original)
            differences.extend(abs(current-original));agreements.append(int(current.argmax()==original.argmax()))
            regrets.append(float(original.max()-original[current.argmax()]))
            a,b=ranks(original),ranks(current)
            if a.std()>0 and b.std()>0:correlations.append(float(np.corrcoef(a,b)[0,1]))
        path=out/(label+'.pth')
        with path.open('xb') as f:torch.save(dict(format_version=candidate.observation_version,
            architecture=candidate.architecture,model_config=candidate.model_config,
            scalar_feature_dim=candidate.scalar_feature_dim,recovery_weight=candidate.recovery_weight,
            state_dict=candidate.state_dict(),pruning=dict(source=str(source),source_sha256=source_hash,**record)),f)
        # Verify the actual artifact through the production loader.
        loaded=load_multiplayer_weights(path,'cpu')
        np.testing.assert_array_equal(scores(loaded,validation[0]),scores(candidate,validation[0]))
        record.update(path=str(path),sha256=digest(path),bytes=path.stat().st_size,
            action_agreement=float(np.mean(agreements)),mean_abs_q_difference=float(np.mean(differences)),
            max_abs_q_difference=float(max(differences)),mean_source_q_regret=float(np.mean(regrets)),
            rank_correlation=float(np.mean(correlations)) if correlations else None)
        report['variants'][label]=record
        print(label,record['parameters'],'parameters; action agreement',record['action_agreement'],flush=True)
    if digest(source)!=source_hash:raise RuntimeError('Source file changed')
    # Snapshot controls for a reproducible future run without changing the original files.
    (out/'training_config.json').write_text(CONFIG.read_text())
    pool=json.loads(POOL.read_text())
    (out/'training_opponents.json').write_text(json.dumps(pool,indent=2))
    report['opponent_hashes']={str(p):digest(p) for p in pool}
    report['status']='prepared'
    (out/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('best_models/pilot_primary_10k_residual/model.pth'))
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
